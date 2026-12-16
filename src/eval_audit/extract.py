"""Extract sanitized, text-free per-case evaluation records from inspect-ai .eval logs.

We intentionally exclude source contexts, candidate responses, and raw completions from
committed artifacts so zero third-party RAGTruth text is redistributed in git. Every
extraction validates split identity, manifest IDs, per-case gold/metadata, protocol
generation config, terminal completeness, and anti-self-judging invariants.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from inspect_ai.log import read_eval_log

from eval_audit.data import load_frozen_split
from eval_audit.pricing import assert_no_self_judging, estimate_cost_usd

EXPECTED_TEMPERATURE = 0.0
EXPECTED_MAX_RETRIES = 0
EXPECTED_MAX_TOKENS = 512
EXPECTED_TIMEOUT_SECONDS = 60


def _effective_config_value(log: Any, field: str) -> Any:
    """Resolve effective GenerateConfig value (CLI model_generate_config overrides plan.config)."""
    cli_cfg = getattr(log.eval, "model_generate_config", None)
    cli_val = getattr(cli_cfg, field, None) if cli_cfg is not None else None
    if cli_val is not None:
        return cli_val
    plan_cfg = getattr(log.plan, "config", None) if getattr(log, "plan", None) else None
    return getattr(plan_cfg, field, None) if plan_cfg is not None else None


def validate_eval_log_config(
    log: Any,
    *,
    expected_max_tokens: int = EXPECTED_MAX_TOKENS,
    expected_timeout: int = EXPECTED_TIMEOUT_SECONDS,
) -> None:
    """Enforce complete pre-registered ITT and generation config on an inspect-ai log."""
    eff_temp = _effective_config_value(log, "temperature")
    eff_retries = _effective_config_value(log, "max_retries")
    eff_max_tok = _effective_config_value(log, "max_tokens")
    eff_cache = _effective_config_value(log, "cache_prompt")
    eff_timeout = _effective_config_value(log, "timeout")
    eff_attempt_timeout = _effective_config_value(log, "attempt_timeout")

    if eff_temp != EXPECTED_TEMPERATURE:
        raise ValueError(
            f"Protocol violation: temperature={eff_temp!r}, expected {EXPECTED_TEMPERATURE}."
        )
    if eff_retries != EXPECTED_MAX_RETRIES:
        raise ValueError(
            f"Protocol violation: max_retries={eff_retries!r}, expected {EXPECTED_MAX_RETRIES}."
        )
    if eff_max_tok != expected_max_tokens:
        raise ValueError(
            f"Protocol violation: max_tokens={eff_max_tok!r}, expected {expected_max_tokens}."
        )
    if eff_cache is not False:
        raise ValueError(f"Protocol violation: cache_prompt={eff_cache!r}, expected False.")
    if eff_timeout != expected_timeout:
        raise ValueError(
            f"Protocol violation: timeout={eff_timeout!r}, expected {expected_timeout}."
        )
    if eff_attempt_timeout != expected_timeout:
        raise ValueError(
            f"Protocol violation: attempt_timeout={eff_attempt_timeout!r}, "
            f"expected {expected_timeout}."
        )

    eval_cfg = getattr(log.eval, "config", None)
    if eval_cfg is None:
        raise ValueError("Protocol violation: missing eval.config ITT flags.")
    if getattr(eval_cfg, "fail_on_error", None) is not False:
        raise ValueError(
            f"Protocol violation: fail_on_error={getattr(eval_cfg, 'fail_on_error', None)!r}, "
            "expected False."
        )
    if getattr(eval_cfg, "score_on_error", None) is not True:
        raise ValueError(
            f"Protocol violation: score_on_error={getattr(eval_cfg, 'score_on_error', None)!r}, "
            "expected True."
        )
    retry_on_error = getattr(eval_cfg, "retry_on_error", None)
    if retry_on_error not in (None, 0):
        raise ValueError(
            f"Protocol violation: retry_on_error={retry_on_error!r}, expected None or 0."
        )


def extract_eval_log(
    log_path: Path,
    out_jsonl: Path,
    *,
    repo_root: Path,
    expected_split: str = "test",
    expected_max_tokens: int = EXPECTED_MAX_TOKENS,
    require_full_split: bool = True,
) -> dict[str, Any]:
    """Convert a verified inspect-ai .eval log into sanitized per-case JSONL records."""
    log = read_eval_log(str(log_path))
    if log.status != "success":
        raise ValueError(
            f"Refusing to extract incomplete/aborted eval log (status={log.status!r}): {log_path}"
        )

    task_args = log.eval.task_args or {}
    actual_split = task_args.get("split", "dev")
    if actual_split != expected_split:
        raise ValueError(
            f"Split mismatch in {log_path}: log ran split={actual_split!r}, "
            f"expected {expected_split!r}."
        )
    if require_full_split and task_args.get("limit") is not None:
        raise ValueError(
            f"Refusing partial run (limit={task_args.get('limit')}) for full split "
            f"{expected_split!r}: {log_path}"
        )

    validate_eval_log_config(log, expected_max_tokens=expected_max_tokens)

    model_id = str(log.eval.model)
    eval_id = str(log.eval.eval_id or "")
    run_id = str(log.eval.run_id or "")
    created = str(log.eval.created or "")
    if not eval_id:
        raise ValueError(f"Missing eval_id in {log_path}.")

    samples = log.samples or []
    if not samples:
        raise ValueError(f"No samples found in eval log: {log_path}")

    # Load verified frozen split (checks manifest SHA-256 and IDs)
    frozen_rows = load_frozen_split(repo_root, expected_split)
    frozen_by_id = {str(r["id"]): r for r in frozen_rows}

    sample_ids = [str(s.id) for s in samples]
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError(f"Duplicate sample IDs in eval log: {log_path}")

    if require_full_split:
        expected_ids = sorted(frozen_by_id.keys())
        if sorted(sample_ids) != expected_ids:
            missing = set(expected_ids) - set(sample_ids)
            extra = set(sample_ids) - set(expected_ids)
            raise ValueError(
                f"Sample ID mismatch vs manifest '{expected_split}' "
                f"(expected {len(expected_ids)}, got {len(sample_ids)}, "
                f"missing={len(missing)}, extra={len(extra)})."
            )
    else:
        unknown = set(sample_ids) - set(frozen_by_id.keys())
        if unknown:
            raise ValueError(
                f"Log contains sample IDs absent from '{expected_split}': {sorted(unknown)[:5]}"
            )

    generators = {str(frozen_by_id[sid]["generator_model"]) for sid in sample_ids}
    assert_no_self_judging(model_id, generators)

    records: list[dict[str, Any]] = []
    for s in sorted(samples, key=lambda x: str(x.id)):
        sid = str(s.id)
        ref = frozen_by_id[sid]
        meta = s.metadata or {}
        score_obj = next(iter((s.scores or {}).values()), None)
        score_meta = (score_obj.metadata or {}) if score_obj else {}

        # Verify sample metadata and target match the verified frozen split
        log_gold = str(s.target).strip().lower() == "true"
        ref_gold = bool(ref["hallucinated"])
        if log_gold != ref_gold:
            raise ValueError(f"Gold mismatch on sample {sid}: log={log_gold}, manifest={ref_gold}.")
        for field in ("source_id", "task_type", "generator_model"):
            if str(meta.get(field, "")) != str(ref[field]):
                raise ValueError(
                    f"Metadata mismatch on sample {sid} field '{field}': "
                    f"log={meta.get(field)!r}, manifest={ref[field]!r}."
                )

        if s.error is not None:
            status = "api_error"
            pred: bool | None = None
            stop_reason: str | None = None
            fence_wrapped = False
        else:
            status = str(score_meta.get("status", "parse_error"))
            pred = score_meta.get("pred")
            if pred is not None:
                pred = bool(pred)
            stop_reason = score_meta.get("stop_reason")
            if stop_reason is None and s.output and s.output.choices:
                stop_reason = str(s.output.choices[0].stop_reason)
            fence_wrapped = bool(score_meta.get("fence_wrapped", False))

        usage = s.output.usage if (s.output and s.output.usage) else None
        in_tok = usage.input_tokens if usage else None
        out_tok = usage.output_tokens if usage else None
        cache_read = usage.input_tokens_cache_read if usage else None
        cache_write = usage.input_tokens_cache_write if usage else None
        cost = estimate_cost_usd(
            model_id,
            in_tok,
            out_tok,
            input_tokens_cache_read=cache_read,
            input_tokens_cache_write=cache_write,
        )

        records.append(
            {
                "id": sid,
                "source_id": str(ref["source_id"]),
                "task_type": str(ref["task_type"]),
                "generator_model": str(ref["generator_model"]),
                "model": model_id,
                "eval_id": eval_id,
                "run_id": run_id,
                "created": created,
                "gold": ref_gold,
                "pred": pred,
                "status": status,
                "stop_reason": stop_reason,
                "fence_wrapped": fence_wrapped,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "input_tokens_cache_read": cache_read,
                "input_tokens_cache_write": cache_write,
                "cost_usd": round(cost, 8) if cost is not None else None,
            }
        )

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, sort_keys=True) + "\n")

    return {
        "model": model_id,
        "eval_id": eval_id,
        "split": expected_split,
        "n_records": len(records),
        "out_jsonl": str(out_jsonl),
    }
