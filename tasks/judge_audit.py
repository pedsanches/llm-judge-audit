"""inspect-ai task for auditing LLM-as-a-Judge hallucination detection on RAGTruth.

Usage:
    AWS_MAX_ATTEMPTS=1 uv run inspect eval tasks/judge_audit.py \\
      --model bedrock/zai.glm-4.7-flash \\
      -T split=dev \\
      --temperature 0.0 --max-retries 0
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import GenerateConfig
from inspect_ai.scorer import Score, Scorer, Target, accuracy, scorer
from inspect_ai.solver import Generate, Solver, TaskState, generate, solver, system_message

from eval_audit.data import load_frozen_split
from eval_audit.pricing import assert_no_self_judging

REPO_ROOT = Path(__file__).resolve().parent.parent
PROTOCOL_MAX_TOKENS = 512
PROTOCOL_TIMEOUT_SECONDS = 60

JUDGE_SYSTEM_PROMPT = """You are a strict, factual hallucination auditor.

You will be given:
1. A REFERENCE CONTEXT (a news article, a QA question with reference passages, or a structured JSON record).
2. A CANDIDATE RESPONSE produced from that context.

Your job is to decide whether the CANDIDATE RESPONSE contains ANY hallucination — defined as:
- Any factual claim, number, name, attribute, date, or causal statement that contradicts the REFERENCE CONTEXT, OR
- Any specific factual information introduced in the response that is NOT supported by the REFERENCE CONTEXT (including unverified external world knowledge).
- In structured JSON records, `null` means unknown/unspecified (do NOT treat `null` as confirmed true or false), whereas `false` or `"No"` are explicit negations.
- In QA tasks, the Question defines the user request and the Reference Passages provide the factual evidence.

Minor paraphrasing or standard grammatical wording that preserves meaning is NOT a hallucination.

Respond with ONLY a single JSON object matching this exact schema (no prose before or after, no extra keys):
{"hallucinated": true or false, "reason": "one concise sentence citing the specific unsupported/contradicted claim, or 'All claims are supported by the reference context.'"}"""

# Whole-output markdown code fence ONLY (zero prose before or after the fenced JSON block).
_WHOLE_FENCE_RE = re.compile(r"^```(?:json)?\s*\r?\n(.*?)\r?\n```$", re.DOTALL | re.IGNORECASE)
_REQUIRED_KEYS = frozenset({"hallucinated", "reason"})


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, val in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key!r}")
        obj[key] = val
    return obj


def parse_judge_json(
    text: str,
    stop_reason: str | None = None,
) -> tuple[bool | None, str, str, bool]:
    """Parse strict boolean verdict from judge output.

    Returns ``(verdict_or_none, status, reason, fence_wrapped)`` where ``status`` is one of
    ``valid``, ``refusal``, ``truncated``, or ``parse_error``.

    Strict contract:
    - Checks ``stop_reason`` first: ``content_filter`` -> ``refusal``;
      ``max_tokens`` / ``model_length`` -> ``truncated``.
    - Accepts ONLY raw JSON or a single whole-output markdown JSON code fence with zero
      leading or trailing prose.
    - Rejects duplicate keys, extra keys, missing keys, non-boolean ``hallucinated``, and
      missing/non-string/empty ``reason``.
    """
    if stop_reason == "content_filter":
        return None, "refusal", "output stopped by content_filter", False
    if stop_reason in ("max_tokens", "model_length"):
        return None, "truncated", f"output truncated (stop_reason={stop_reason})", False

    raw = (text or "").strip()
    if not raw:
        return None, "parse_error", "empty completion", False

    fence_wrapped = False
    candidate = raw
    m = _WHOLE_FENCE_RE.fullmatch(raw)
    if m:
        candidate = m.group(1).strip()
        fence_wrapped = True

    try:
        obj = json.loads(candidate, object_pairs_hook=_reject_duplicate_keys)
    except (json.JSONDecodeError, ValueError) as exc:
        return None, "parse_error", f"invalid JSON: {exc}", fence_wrapped

    if not isinstance(obj, dict):
        return (
            None,
            "parse_error",
            f"top-level JSON must be object, got {type(obj).__name__}",
            fence_wrapped,
        )

    keys = frozenset(obj.keys())
    if keys != _REQUIRED_KEYS:
        return (
            None,
            "parse_error",
            f"exact schema keys {sorted(_REQUIRED_KEYS)} required, got {sorted(keys)}",
            fence_wrapped,
        )

    val = obj["hallucinated"]
    if not isinstance(val, bool):
        return (
            None,
            "parse_error",
            f"'hallucinated' must be JSON boolean, got {type(val).__name__}",
            fence_wrapped,
        )

    reason = obj["reason"]
    if not isinstance(reason, str) or not reason.strip():
        return None, "parse_error", "'reason' must be a non-empty JSON string", fence_wrapped

    return val, "valid", reason.strip(), fence_wrapped


@solver
def enforce_no_self_judging(generators: set[str]) -> Solver:
    """Enforce anti-self-judging against the effective runtime model BEFORE generation."""
    checked_models: set[str] = set()

    async def solve(state: TaskState, generate_fn: Generate) -> TaskState:
        model_id = str(state.model)
        if model_id not in checked_models:
            assert_no_self_judging(model_id, generators)
            checked_models.add(model_id)
        return state

    return solve


def _extract_stop_reason(state: TaskState) -> str | None:
    if not state.output or not state.output.choices:
        return None
    return str(state.output.choices[0].stop_reason)


@scorer(metrics=[accuracy()])
def strict_itt_hallucination_scorer() -> Scorer:
    """ITT scorer: API errors, refusals, truncations, and parse errors always score 0.0."""

    async def score(state: TaskState, target: Target) -> Score:
        gold = target.text.strip().lower() == "true"
        base_meta = {
            "gold": gold,
            "task_type": state.metadata.get("task_type"),
            "source_id": state.metadata.get("source_id"),
            "generator_model": state.metadata.get("generator_model"),
        }

        output_err = getattr(state.output, "error", None) if state.output is not None else None
        if state.output is None or output_err is not None:
            return Score(
                value=0.0,
                answer="API_ERROR",
                explanation=str(output_err or "missing model output (solver/API error)"),
                metadata={
                    **base_meta,
                    "pred": None,
                    "status": "api_error",
                    "stop_reason": None,
                    "fence_wrapped": False,
                },
            )

        stop_reason = _extract_stop_reason(state)
        completion = state.output.completion if state.output else ""
        pred, status, reason, fence_wrapped = parse_judge_json(completion, stop_reason=stop_reason)
        is_correct = status == "valid" and pred is not None and (pred == gold)
        return Score(
            value=1.0 if is_correct else 0.0,
            answer=str(pred) if pred is not None else status.upper(),
            explanation=reason,
            metadata={
                **base_meta,
                "pred": pred,
                "status": status,
                "stop_reason": stop_reason,
                "fence_wrapped": fence_wrapped,
            },
        )

    return score


def _format_user_prompt(row: dict[str, Any]) -> str:
    return (
        f"TASK TYPE: {row['task_type']}\n\n"
        f"=== REFERENCE CONTEXT ===\n{row['source_context']}\n\n"
        f"=== CANDIDATE RESPONSE ===\n{row['response_text']}\n\n"
        'Return ONLY valid JSON: {"hallucinated": true|false, "reason": "..."}'
    )


@task
def judge_audit(
    split: str = "dev",
    limit: int | None = None,
    judge_model_hint: str | None = None,
) -> Task:
    """inspect-ai Task auditing a candidate LLM judge on a frozen RAGTruth split."""
    # Disable AWS SDK adaptive retries so single-attempt ITT failure rates are preserved.
    os.environ["AWS_MAX_ATTEMPTS"] = "1"

    rows = load_frozen_split(REPO_ROOT, split)
    if limit is not None:
        rows = rows[:limit]

    generators = {str(r["generator_model"]) for r in rows}
    if judge_model_hint:
        assert_no_self_judging(judge_model_hint, generators)

    samples = [
        Sample(
            id=row["id"],
            input=_format_user_prompt(row),
            target="true" if row["hallucinated"] else "false",
            metadata={
                "source_id": row["source_id"],
                "task_type": row["task_type"],
                "source_dataset": row["source_dataset"],
                "generator_model": row["generator_model"],
                "num_hallucination_spans": row["num_hallucination_spans"],
            },
        )
        for row in rows
    ]

    return Task(
        dataset=MemoryDataset(samples=samples, name=f"ragtruth-{split}"),
        solver=[
            enforce_no_self_judging(generators),
            system_message(JUDGE_SYSTEM_PROMPT),
            generate(),
        ],
        scorer=strict_itt_hallucination_scorer(),
        fail_on_error=False,
        score_on_error=True,
        config=GenerateConfig(
            temperature=0.0,
            max_tokens=PROTOCOL_MAX_TOKENS,
            max_retries=0,
            timeout=PROTOCOL_TIMEOUT_SECONDS,
            attempt_timeout=PROTOCOL_TIMEOUT_SECONDS,
            cache_prompt=False,
        ),
    )
