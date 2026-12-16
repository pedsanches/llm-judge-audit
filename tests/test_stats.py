"""Unit and contract tests for statistical primitives, guards, and strict parser."""

from __future__ import annotations

import math

import pytest

from eval_audit.pricing import assert_no_self_judging, estimate_cost_usd
from eval_audit.stats import (
    aa_reliability,
    bootstrap_kappa_curve,
    cohens_kappa,
    exact_mcnemar,
    itt_summary,
    mcnemar_power_n,
    power_first_report,
    wilson_ci,
)
from tasks.judge_audit import parse_judge_json


def test_exact_mcnemar_reproduces_published_sol_numbers() -> None:
    # Sol #1071: b=5, c=10 over N=176 -> p = 0.3018
    a = [True] * 140 + [False] * 21 + [False] * 5 + [True] * 10
    b = [True] * 140 + [False] * 21 + [True] * 5 + [False] * 10
    res = exact_mcnemar(a, b)
    assert res["b_only_second_correct"] == 5
    assert res["c_only_first_correct"] == 10
    assert math.isclose(res["p_value_exact"], 0.301758, abs_tol=1e-4)

    # Sol #1127: b=31, c=12 over N=176 -> p = 0.0054
    a2 = [True] * 120 + [False] * 13 + [False] * 31 + [True] * 12
    b2 = [True] * 120 + [False] * 13 + [True] * 31 + [False] * 12
    res2 = exact_mcnemar(a2, b2)
    assert res2["b_only_second_correct"] == 31
    assert res2["c_only_first_correct"] == 12
    assert math.isclose(res2["p_value_exact"], 0.005375, abs_tol=1e-4)


def test_itt_penalizes_parse_errors_and_exposes_selection_bias() -> None:
    records = [
        {"gold": True, "pred": True, "status": "valid", "cost_usd": 0.001},
        {"gold": False, "pred": False, "status": "valid", "cost_usd": 0.001},
        {"gold": True, "pred": None, "status": "parse_error", "cost_usd": 0.001},
        {"gold": False, "pred": None, "status": "api_error", "cost_usd": 0.001},
    ]
    summary = itt_summary(records)
    assert summary["complete_case_accuracy"] == 1.0
    assert summary["itt_accuracy"] == 0.5
    assert summary["selection_bias_gap_pp"] == 50.0
    assert summary["n_invalid"] == 2
    assert summary["cost_attribution_complete"] is True
    assert math.isclose(summary["cost_per_itt_correct_usd"], 0.002, abs_tol=1e-9)


def test_missing_price_trips_cost_attribution_guard() -> None:
    assert estimate_cost_usd("bedrock/unknown-model", 100, 50) is None
    records = [{"gold": True, "pred": True, "status": "valid", "cost_usd": None}]
    summary = itt_summary(records)
    assert summary["cost_attribution_complete"] is False
    assert summary["cost_per_itt_correct_usd"] is None


def test_anti_self_judging_guard() -> None:
    with pytest.raises(ValueError, match="Anti-self-judging guard"):
        assert_no_self_judging("openai/gpt-4o-mini", {"gpt-4-0613", "llama-2-70b-chat"})
    # Disjoint judge families pass cleanly
    assert_no_self_judging(
        "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        {"gpt-4-0613", "llama-2-70b-chat", "mistral-7B-instruct"},
    )


def test_power_first_report_enforces_key_order_and_blocks_release_false() -> None:
    rep = power_first_report(
        baseline_rate=0.80,
        target_delta=0.05,
        arms={"a": {"rate": 0.80}, "b": {"rate": 0.75}},
        observed_n_per_arm=50,
    )
    assert list(rep.keys())[0] == "power"
    assert rep["power"]["blocks_release"] is False
    assert rep["power"]["is_powered"] is False
    assert rep["power"]["required_n_per_arm"] > 1000


def test_kappa_and_bootstrap_ci_shrinks_with_n() -> None:
    y_true = ([True] * 50 + [False] * 50) * 3
    # 80% agreement
    y_pred = list(y_true)
    for i in range(0, len(y_pred), 5):
        y_pred[i] = not y_pred[i]
    k = cohens_kappa(y_true, y_pred)
    assert math.isclose(k, 0.6, abs_tol=1e-6)
    curve = bootstrap_kappa_curve(y_true, y_pred, sample_sizes=(30, 150, 300), n_boot=400, seed=7)
    assert curve[0]["ci95_width"] > curve[1]["ci95_width"] > curve[2]["ci95_width"]


def test_aa_reliability_analytical_null_bound() -> None:
    p1 = [True] * 50 + [False] * 50
    p2 = list(p1)
    for i in range(10):
        p2[i] = not p2[i]
    c1 = [True] * 100
    c2 = [False] * 10 + [True] * 90
    res = aa_reliability(p1, p2, c1, c2)
    assert res["prediction_flip_count"] == 10
    assert res["analytical_null_p95_abs_diff"] >= 6
    # Connor (1987): ((1.96*sqrt(0.20) + 0.8416*sqrt(0.1975))^2) / 0.05^2 = 625.54 -> 626
    assert mcnemar_power_n(0.05, 0.20) == 626


def test_parse_judge_json_strict() -> None:
    assert parse_judge_json('{"hallucinated": true, "reason": "bad"}')[0] is True
    assert parse_judge_json('```json\n{"hallucinated": false, "reason": "ok"}\n```')[0] is False
    # Strings "true" or missing key must fail strict ITT schema
    assert parse_judge_json('{"hallucinated": "true"}')[1] == "parse_error"
    assert parse_judge_json("Yes, it hallucinated")[1] == "parse_error"
    assert wilson_ci(0, 10)[0] == 0.0
