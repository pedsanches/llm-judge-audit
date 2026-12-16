"""Unit and contract tests for statistical primitives, guards, manifest integrity, and strict parser."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from eval_audit.data import load_frozen_split
from eval_audit.pricing import assert_no_self_judging, estimate_cost_usd
from eval_audit.stats import (
    aa_reliability,
    clopper_pearson_upper,
    cohens_kappa,
    cohens_kappa_multiclass,
    encode_gold_labels,
    encode_itt_pred_labels,
    evaluate_promotion_decision,
    exact_mcnemar,
    itt_summary,
    mcnemar_exact_power,
    mcnemar_mde,
    mcnemar_power_n,
    newcombe_paired_ci,
    power_first_report,
    select_anchor_size,
    stratified_bootstrap_kappa_ci,
    subsampling_kappa_curve,
    wilson_ci,
)
from tasks.judge_audit import parse_judge_json


def test_exact_mcnemar_reproduces_published_sol_numbers_and_newcombe_ci() -> None:
    # Sol #1071: b=5, c=10 over N=176 -> p = 0.3018
    a = [True] * 140 + [False] * 21 + [False] * 5 + [True] * 10
    b = [True] * 140 + [False] * 21 + [True] * 5 + [False] * 10
    res = exact_mcnemar(a, b)
    assert res["b_only_second_correct"] == 5
    assert res["c_only_first_correct"] == 10
    assert math.isclose(res["p_value_exact"], 0.301758, abs_tol=1e-4)
    assert res["ci_method"] == "newcombe_method_10"
    assert res["delta_ci95_pp"][0] < res["delta_pp"] < res["delta_ci95_pp"][1]

    # Sol #1127: b=31, c=12 over N=176 -> p = 0.0054
    a2 = [True] * 120 + [False] * 13 + [False] * 31 + [True] * 12
    b2 = [True] * 120 + [False] * 13 + [True] * 31 + [False] * 12
    res2 = exact_mcnemar(a2, b2)
    assert res2["b_only_second_correct"] == 31
    assert res2["c_only_first_correct"] == 12
    assert math.isclose(res2["p_value_exact"], 0.005375, abs_tol=1e-4)
    assert res2["delta_ci95_pp"][0] > 0.0

    # Zero discordant pairs must NOT collapse Newcombe Method 10 CI to [0, 0]
    lo, hi = newcombe_paired_ci(360, 0, 0, 90)
    assert lo < 0.0 < hi
    lo_all, hi_all = newcombe_paired_ci(450, 0, 0, 0)
    assert lo_all < 0.0 < hi_all


def test_itt_3class_kappa_does_not_fabricate_predictions() -> None:
    # All-invalid outputs must give kappa_itt = 0.0 (NOT negative from not-gold imputation)
    all_invalid = [
        {"gold": i < 168, "pred": None, "status": "parse_error", "cost_usd": 0.001}
        for i in range(450)
    ]
    summary = itt_summary(all_invalid)
    assert summary["itt_accuracy"] == 0.0
    assert summary["kappa_itt"] == 0.0
    assert summary["complete_case_accuracy"] is None
    assert summary["kappa_complete_case"] is None

    # Constant degenerate predictions and gold -> undefined kappa (None), consistently everywhere
    assert cohens_kappa([True] * 10, [True] * 10) is None
    assert cohens_kappa_multiclass(["clean"] * 10, ["clean"] * 10) is None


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


def test_missing_price_and_unexpected_cache_tokens_trip_cost_guard() -> None:
    assert estimate_cost_usd("bedrock/unknown-model", 100, 50) is None
    # Non-zero cache read/write tokens must return None rather than billing standard rate
    assert (
        estimate_cost_usd(
            "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
            1000,
            100,
            input_tokens_cache_read=500,
        )
        is None
    )
    records = [{"gold": True, "pred": True, "status": "valid", "cost_usd": None}]
    summary = itt_summary(records)
    assert summary["cost_attribution_complete"] is False
    assert summary["total_cost_usd"] is None
    assert summary["cost_per_itt_correct_usd"] is None


def test_anti_self_judging_guard() -> None:
    with pytest.raises(ValueError, match="Anti-self-judging guard"):
        assert_no_self_judging("openai/gpt-4o-mini", {"gpt-4-0613", "llama-2-70b-chat"})
    assert_no_self_judging(
        "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        {"gpt-4-0613", "llama-2-70b-chat", "mistral-7B-instruct"},
    )


def test_power_first_report_key_order_and_infeasible_boundary_resilience() -> None:
    rep = power_first_report(
        baseline_rate=0.80,
        target_delta=0.05,
        arms={"a": {"rate": 0.80}, "b": {"rate": 0.75}},
        observed_n_per_arm=50,
    )
    assert list(rep.keys())[0] == "power"
    assert rep["power"]["status"] == "available"
    assert rep["power"]["blocks_release"] is False
    assert rep["power"]["is_powered"] is False
    assert rep["power"]["required_n_per_arm"] > 1000

    # Boundary rates (100% or <=5%) must NOT crash reporting
    rep_100 = power_first_report(baseline_rate=1.0, target_delta=0.05, arms={})
    assert rep_100["power"]["status"] == "unavailable"
    assert rep_100["power"]["required_n_per_arm"] is None

    rep_low = power_first_report(baseline_rate=0.04, target_delta=0.05, arms={})
    assert rep_low["power"]["status"] == "unavailable"


def test_exact_mcnemar_power_and_mde_enumeration() -> None:
    # Verify exact binomial enumeration matches independent reference values
    assert math.isclose(mcnemar_exact_power(626, 0.20, 0.05), 0.7789, abs_tol=1e-3)
    assert mcnemar_power_n(0.05, 0.20) == 658
    mde_15 = mcnemar_mde(450, 0.15)
    mde_20 = mcnemar_mde(450, 0.20)
    assert mde_15 is not None and math.isclose(mde_15 * 100.0, 5.25, abs_tol=0.03)
    assert mde_20 is not None and math.isclose(mde_20 * 100.0, 6.06, abs_tol=0.03)
    # Unreachable MDE for tiny discordant rate
    assert mcnemar_mde(20, 0.05) is None


def test_subsampling_without_replacement_and_bootstrap_ci() -> None:
    records = []
    tasks = ["Data2txt", "QA", "Summary"]
    for i in range(300):
        gold = (i % 2) == 0
        pred = (not gold) if (i % 5 == 0) else gold
        records.append({"gold": gold, "pred": pred, "status": "valid", "task_type": tasks[i % 3]})
    y_true = encode_gold_labels(records)
    y_pred = encode_itt_pred_labels(records)
    strata = [r["task_type"] for r in records]

    curve = subsampling_kappa_curve(
        y_true, y_pred, sample_sizes=(30, 150, 300), n_reps=300, seed=7, strata=strata
    )
    assert curve[0]["interval95_width"] > curve[1]["interval95_width"]
    # At n = N without replacement, error against full-sample kappa is identically 0
    assert curve[2]["interval95_width"] == 0.0
    assert curve[2]["prob_abs_error_ge_015"] == 0.0
    assert select_anchor_size(curve, max_prob_abs_error_015=0.05) is not None

    boot = stratified_bootstrap_kappa_ci(y_true, y_pred, n_boot=300, seed=7, strata=strata)
    assert boot["ci95_low"] < boot["point_estimate_kappa"] < boot["ci95_high"]


def test_aa_reliability_diagnostics_and_promotion_rule() -> None:
    r1 = [{"gold": i % 2 == 0, "pred": i % 2 == 0, "status": "valid"} for i in range(450)]
    r2 = [dict(x) for x in r1]
    res0 = aa_reliability(r1, r2)
    assert res0["prediction_flip_count"] == 0
    # One-sided 95% upper bound for 0/450 flips is ~0.66%
    assert math.isclose(res0["prediction_flip_rate_upper95_onesided"], 0.0066, abs_tol=2e-4)
    assert math.isclose(clopper_pearson_upper(0, 450), 0.006635, abs_tol=1e-4)

    # Unrounded promotion rule check
    dec_yes = evaluate_promotion_decision(
        {"delta_exact": 0.0301, "p_value_exact_unrounded": 0.049}, min_delta=0.03, alpha=0.05
    )
    assert dec_yes["verdict"] == "promote_strong"
    dec_no = evaluate_promotion_decision(
        {"delta_exact": 0.0299, "p_value_exact_unrounded": 0.001}, min_delta=0.03, alpha=0.05
    )
    assert dec_no["verdict"] == "prefer_cheap"


def test_parse_judge_json_strict_contract() -> None:
    # Valid raw JSON
    v, st, rsn, fw = parse_judge_json('{"hallucinated": true, "reason": "Wrong date."}')
    assert (v, st, fw) == (True, "valid", False) and rsn == "Wrong date."
    # Valid whole-output fenced JSON (no prose outside fence)
    v2, st2, _, fw2 = parse_judge_json(
        '```json\n{"hallucinated": false, "reason": "All claims supported."}\n```'
    )
    assert (v2, st2, fw2) == (False, "valid", True)
    # Reject prose surrounding JSON
    assert (
        parse_judge_json('Here is the result: {"hallucinated": true, "reason": "bad"}')[1]
        == "parse_error"
    )
    assert parse_judge_json('{"hallucinated": true, "reason": "bad"} thanks!')[1] == "parse_error"
    # Reject duplicate keys
    assert (
        parse_judge_json('{"hallucinated": true, "hallucinated": false, "reason": "dup"}')[1]
        == "parse_error"
    )
    # Reject extra keys
    assert (
        parse_judge_json('{"hallucinated": true, "reason": "ok", "extra": 1}')[1] == "parse_error"
    )
    # Reject missing, numeric, or empty reason
    assert parse_judge_json('{"hallucinated": true}')[1] == "parse_error"
    assert parse_judge_json('{"hallucinated": true, "reason": 123}')[1] == "parse_error"
    assert parse_judge_json('{"hallucinated": true, "reason": "   "}')[1] == "parse_error"
    # Reject non-bool hallucinated
    assert parse_judge_json('{"hallucinated": "true", "reason": "ok"}')[1] == "parse_error"
    # Check stop_reason before parse
    assert (
        parse_judge_json('{"hallucinated": true, "reason": "ok"}', stop_reason="content_filter")[1]
        == "refusal"
    )
    assert (
        parse_judge_json('{"hallucinated": true, "reason": "ok"}', stop_reason="max_tokens")[1]
        == "truncated"
    )
    assert wilson_ci(0, 10)[0] == 0.0


def test_load_frozen_split_rejects_tampered_file(tmp_path: Path) -> None:
    (tmp_path / "manifests").mkdir()
    (tmp_path / "data" / "frozen").mkdir(parents=True)
    row = {
        "id": "1",
        "source_id": "s1",
        "task_type": "QA",
        "generator_model": "gpt-4-0613",
        "hallucinated": False,
        "source_context": "ctx",
        "response_text": "resp",
    }
    (tmp_path / "data" / "frozen" / "dev.jsonl").write_text(
        json.dumps(row, sort_keys=True) + "\n", encoding="utf-8"
    )
    manifest = {
        "splits": {
            "dev": {
                "n": 1,
                "ids": ["1"],
                "sha256": "0" * 64,
            }
        }
    }
    (tmp_path / "manifests" / "dataset_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_frozen_split(tmp_path, "dev")
