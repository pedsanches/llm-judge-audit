"""inspect-ai task for auditing LLM-as-a-Judge hallucination detection on RAGTruth.

Usage:
    uv run inspect eval tasks/judge_audit.py \\
      --model bedrock/zai.glm-4.7-flash \\
      -T split=dev \\
      --temperature 0.0 --max-retries 0
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import GenerateConfig
from inspect_ai.scorer import Score, Scorer, Target, accuracy, scorer
from inspect_ai.solver import TaskState, generate, system_message

from eval_audit.data import load_frozen_split
from eval_audit.pricing import assert_no_self_judging

REPO_ROOT = Path(__file__).resolve().parent.parent

JUDGE_SYSTEM_PROMPT = """You are a strict, factual hallucination auditor.

You will be given:
1. A REFERENCE CONTEXT (an article, set of passages, or structured JSON record).
2. A CANDIDATE RESPONSE produced from that context.

Your job is to decide whether the CANDIDATE RESPONSE contains ANY hallucination — defined as:
- Any factual claim, number, name, attribute, date, or causal statement that contradicts the REFERENCE CONTEXT, OR
- Any specific information introduced in the response that is NOT supported by the REFERENCE CONTEXT (including treating a null/missing field as a stated fact unless clearly stated in context).

Minor paraphrasing or standard grammatical wording that preserves meaning is NOT a hallucination.

Respond with ONLY a single valid JSON object matching this exact schema (no markdown fences, no extra text):
{"hallucinated": true or false, "reason": "one concise sentence citing the specific unsupported/contradicted claim, or 'All claims are supported by the reference context.'"}"""

_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_BRACE_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_judge_json(text: str) -> tuple[bool | None, str, str]:
    """Parse strict boolean verdict from judge output.

    Returns ``(verdict_or_none, status, reason)`` where status is ``valid`` or ``parse_error``.
    Never coerces ambiguous strings into booleans: invalid schema is an explicit ITT failure.
    """
    raw = (text or "").strip()
    if not raw:
        return None, "parse_error", "empty completion"

    candidate = raw
    m = _FENCE_RE.search(raw)
    if m:
        candidate = m.group(1).strip()
    elif not raw.startswith("{"):
        m2 = _BRACE_RE.search(raw)
        if m2:
            candidate = m2.group(0).strip()

    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError as exc:
        return None, "parse_error", f"invalid JSON: {exc}"

    if not isinstance(obj, dict) or "hallucinated" not in obj:
        return None, "parse_error", "missing required 'hallucinated' key"

    val = obj["hallucinated"]
    if not isinstance(val, bool):
        return None, "parse_error", f"'hallucinated' must be JSON boolean, got {type(val).__name__}"

    reason = str(obj.get("reason", "")).strip()
    return val, "valid", reason


@scorer(metrics=[accuracy()])
def strict_itt_hallucination_scorer() -> Scorer:
    """ITT scorer: parse errors or missing outputs always score 0.0 (incorrect)."""

    async def score(state: TaskState, target: Target) -> Score:
        gold = target.text.strip().lower() == "true"
        completion = state.output.completion if state.output else ""
        pred, status, reason = parse_judge_json(completion)
        is_correct = status == "valid" and pred is not None and (pred == gold)
        return Score(
            value=1.0 if is_correct else 0.0,
            answer=str(pred) if pred is not None else "INVALID",
            explanation=reason,
            metadata={
                "gold": gold,
                "pred": pred,
                "status": status,
                "task_type": state.metadata.get("task_type"),
                "source_id": state.metadata.get("source_id"),
                "generator_model": state.metadata.get("generator_model"),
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
    split: str = "dev", limit: int | None = None, judge_model_hint: str | None = None
) -> Task:
    """inspect-ai Task auditing a candidate LLM judge on a frozen RAGTruth split."""
    rows = load_frozen_split(REPO_ROOT, split)
    if limit is not None:
        rows = rows[:limit]

    if judge_model_hint:
        generators = {r["generator_model"] for r in rows}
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
            system_message(JUDGE_SYSTEM_PROMPT),
            generate(),
        ],
        scorer=strict_itt_hallucination_scorer(),
        config=GenerateConfig(
            temperature=0.0,
            max_tokens=256,
            max_retries=0,
        ),
    )
