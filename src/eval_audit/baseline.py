"""Zero-LLM lexical baseline for hallucination detection on RAGTruth.

Computes the fraction of response content tokens absent from the source context
(novelty rate). Thresholds are frozen from the ``dev`` split **per task type**
(Data2txt, QA, Summary) to maximize within-task Cohen's kappa, avoiding a strawman
pooled threshold that exploits task-level base-rate differences (Simpson's paradox).
"""

from __future__ import annotations

import re
from typing import Any

from eval_audit.stats import cohens_kappa, itt_summary

FROZEN_DEV_THRESHOLDS: dict[str, float] = {
    "Data2txt": 0.61,
    "QA": 0.30,
    "Summary": 0.48,
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "by",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "his",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "she",
        "that",
        "the",
        "their",
        "them",
        "they",
        "this",
        "to",
        "was",
        "were",
        "which",
        "who",
        "will",
        "with",
        "would",
        "can",
        "could",
        "also",
        "not",
        "but",
        "if",
        "than",
        "then",
        "there",
        "these",
        "those",
        "we",
        "you",
        "your",
    }
)


def _content_tokens(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1 and t not in _STOPWORDS]


def lexical_novelty_score(source_context: str, response_text: str) -> float:
    """Fraction of response content tokens not present anywhere in source_context."""
    src_vocab = set(_content_tokens(source_context))
    resp_tokens = _content_tokens(response_text)
    if not resp_tokens:
        return 0.0
    novel = sum(1 for tok in resp_tokens if tok not in src_vocab)
    return novel / len(resp_tokens)


def _grid_search_tau(rows: list[dict[str, Any]]) -> tuple[float, float]:
    scores = [lexical_novelty_score(r["source_context"], r["response_text"]) for r in rows]
    gold = [bool(r["hallucinated"]) for r in rows]
    best_tau = 0.5
    best_kappa = -2.0
    for step in range(5, 96):
        tau = step / 100.0
        preds = [s >= tau for s in scores]
        k = cohens_kappa(gold, preds)
        if k is not None and k > best_kappa:
            best_kappa = k
            best_tau = tau
    return round(best_tau, 2), round(best_kappa, 4)


def tune_lexical_threshold(dev_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Tune per-task-type novelty thresholds strictly on dev to maximize Cohen's kappa."""
    global_tau, global_kappa = _grid_search_tau(dev_rows)
    by_task: dict[str, dict[str, Any]] = {}
    for tt in sorted({str(r["task_type"]) for r in dev_rows}):
        sub = [r for r in dev_rows if r["task_type"] == tt]
        tau, k = _grid_search_tau(sub)
        by_task[tt] = {"threshold": tau, "dev_kappa": k, "dev_n": len(sub)}
    return {
        "mode": "per_task_type",
        "frozen_thresholds": dict(FROZEN_DEV_THRESHOLDS),
        "by_task": by_task,
        "pooled_reference": {
            "threshold": global_tau,
            "dev_kappa": global_kappa,
            "dev_n": len(dev_rows),
        },
    }


def evaluate_lexical_baseline(
    rows: list[dict[str, Any]],
    thresholds_by_task: dict[str, float] | float = FROZEN_DEV_THRESHOLDS,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Apply frozen lexical threshold(s) and return ITT summary + per-case records."""
    records: list[dict[str, Any]] = []
    for r in rows:
        score = lexical_novelty_score(r["source_context"], r["response_text"])
        tau = (
            thresholds_by_task[str(r["task_type"])]
            if isinstance(thresholds_by_task, dict)
            else float(thresholds_by_task)
        )
        pred = score >= tau
        records.append(
            {
                "id": r["id"],
                "source_id": r["source_id"],
                "task_type": r["task_type"],
                "generator_model": r["generator_model"],
                "model": "lexical-novelty-baseline",
                "gold": bool(r["hallucinated"]),
                "pred": pred,
                "status": "valid",
                "stop_reason": "deterministic",
                "fence_wrapped": False,
                "score": round(score, 4),
                "cost_usd": 0.0,
            }
        )
    return itt_summary(records), records
