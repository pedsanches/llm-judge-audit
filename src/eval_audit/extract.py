"""Extract sanitized, text-free per-case evaluation records from inspect-ai .eval logs.

We intentionally exclude source contexts, candidate responses, and raw completions from
committed artifacts so zero third-party RAGTruth text is redistributed in git.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from inspect_ai.log import read_eval_log

from eval_audit.pricing import assert_no_self_judging, estimate_cost_usd


def extract_eval_log(
    log_path: Path, out_jsonl: Path, expected_split: str | None = None
) -> dict[str, Any]:
    """Convert an inspect-ai .eval log into sanitized per-case JSONL records."""
    log = read_eval_log(str(log_path))
    model_id = log.eval.model
    samples = log.samples or []
    if not samples:
        raise ValueError(f"No samples found in eval log: {log_path}")

    generators = {
        str(s.metadata.get("generator_model", ""))
        for s in samples
        if s.metadata and s.metadata.get("generator_model")
    }
    if generators:
        assert_no_self_judging(model_id, generators)

    records: list[dict[str, Any]] = []
    for s in sorted(samples, key=lambda x: str(x.id)):
        meta = s.metadata or {}
        score_obj = next(iter((s.scores or {}).values()), None)
        score_meta = (score_obj.metadata or {}) if score_obj else {}

        gold = bool(score_meta.get("gold", str(s.target).strip().lower() == "true"))
        if s.error is not None:
            status = "api_error"
            pred = None
        else:
            status = str(score_meta.get("status", "parse_error"))
            pred = score_meta.get("pred")
            if pred is not None:
                pred = bool(pred)

        usage = s.output.usage if (s.output and s.output.usage) else None
        in_tok = usage.input_tokens if usage else None
        out_tok = usage.output_tokens if usage else None
        cost = estimate_cost_usd(model_id, in_tok, out_tok)

        records.append(
            {
                "id": str(s.id),
                "source_id": str(meta.get("source_id", "")),
                "task_type": str(meta.get("task_type", "")),
                "generator_model": str(meta.get("generator_model", "")),
                "model": model_id,
                "gold": gold,
                "pred": pred,
                "status": status,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "cost_usd": round(cost, 8) if cost is not None else None,
            }
        )

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, sort_keys=True) + "\n")

    return {
        "model": model_id,
        "split": expected_split or log.eval.task_args.get("split"),
        "n_records": len(records),
        "out_jsonl": str(out_jsonl),
    }
