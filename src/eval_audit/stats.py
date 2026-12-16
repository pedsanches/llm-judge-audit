"""Statistical primitives for rigorous LLM-as-a-Judge evaluation audits.

Covers:
- Intention-to-treat (ITT) vs. complete-case metrics (invalid JSON/timeouts count as errors).
- Exact two-sided McNemar test on paired binary outcomes + paired difference CI.
- Cohen's kappa + stratified bootstrap CIs across human-anchor sample sizes (n=30..N).
- A/A test-retest reliability and analytical null distribution of |b - c| from p_disc.
- Power calculations (paired McNemar and two-proportion online champion/challenger) and
  power-first experiment reports where ``power`` is guaranteed to precede ``arms``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import binomtest, norm


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score confidence interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 1.0)
    z = float(norm.ppf(1.0 - alpha / 2.0))
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def cohens_kappa(y_true: list[bool], y_pred: list[bool]) -> float:
    """Binary Cohen's kappa between human ground truth and judge predictions."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must have equal non-zero length.")
    n = len(y_true)
    tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t and p)
    tn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if not t and not p)
    fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if not t and p)
    fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t and not p)
    po = (tp + tn) / n
    p_true_pos = (tp + fn) / n
    p_pred_pos = (tp + fp) / n
    pe = p_true_pos * p_pred_pos + (1.0 - p_true_pos) * (1.0 - p_pred_pos)
    if math.isclose(1.0 - pe, 0.0, abs_tol=1e-12):
        return 1.0 if math.isclose(po, 1.0, abs_tol=1e-12) else 0.0
    return (po - pe) / (1.0 - pe)


def confusion_counts(y_true: list[bool], y_pred: list[bool]) -> dict[str, int]:
    tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t and p)
    tn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if not t and not p)
    fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if not t and p)
    fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t and not p)
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def itt_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute ITT vs. complete-case accuracy, kappa, confusion matrix, and cost metrics.

    Each record requires:
      - ``gold`` (bool): human ground truth (hallucinated or not)
      - ``pred`` (bool | None): judge prediction; None if parse_error/api_error/refusal
      - ``status`` (str): one of ``valid``, ``parse_error``, ``api_error``, ``refusal``
      - ``cost_usd`` (float | None): estimated USD cost for this call
    """
    n_total = len(records)
    if n_total == 0:
        raise ValueError("records must be non-empty.")

    valid = [r for r in records if r["status"] == "valid" and r["pred"] is not None]
    n_valid = len(valid)
    n_invalid = n_total - n_valid

    status_counts: dict[str, int] = {}
    for r in records:
        status_counts[r["status"]] = status_counts.get(r["status"], 0) + 1

    # ITT correctness: invalid outputs ALWAYS count as incorrect
    itt_correct_flags = [
        (r["status"] == "valid" and r["pred"] is not None and bool(r["pred"]) == bool(r["gold"]))
        for r in records
    ]
    n_itt_correct = sum(itt_correct_flags)
    itt_acc = n_itt_correct / n_total
    itt_ci = wilson_ci(n_itt_correct, n_total)

    # Complete-case accuracy (excludes invalid outputs; shown explicitly to expose selection bias)
    cc_correct = sum(1 for r in valid if bool(r["pred"]) == bool(r["gold"]))
    cc_acc = cc_correct / n_valid if n_valid > 0 else 0.0
    cc_ci = wilson_ci(cc_correct, n_valid) if n_valid > 0 else (0.0, 1.0)

    # ITT kappa: treat invalid predictions as the OPPOSITE of gold (conservative ITT penalty)
    itt_gold = [bool(r["gold"]) for r in records]
    itt_pred = [
        bool(r["pred"])
        if (r["status"] == "valid" and r["pred"] is not None)
        else (not bool(r["gold"]))
        for r in records
    ]
    kappa_itt = cohens_kappa(itt_gold, itt_pred)

    cc_gold = [bool(r["gold"]) for r in valid]
    cc_pred = [bool(r["pred"]) for r in valid]
    kappa_cc = cohens_kappa(cc_gold, cc_pred) if n_valid > 0 else 0.0
    cm_cc = (
        confusion_counts(cc_gold, cc_pred) if n_valid > 0 else {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
    )

    # Sensitivity (hallucination recall) and specificity on ITT
    pos_records = [r for r in records if r["gold"]]
    neg_records = [r for r in records if not r["gold"]]
    itt_halluc_recall = (
        sum(1 for r in pos_records if r["status"] == "valid" and r["pred"] is True)
        / len(pos_records)
        if pos_records
        else 0.0
    )
    itt_clean_specificity = (
        sum(1 for r in neg_records if r["status"] == "valid" and r["pred"] is False)
        / len(neg_records)
        if neg_records
        else 0.0
    )

    missing_price = sum(1 for r in records if r.get("cost_usd") is None)
    cost_complete = missing_price == 0
    total_cost = sum(float(r["cost_usd"]) for r in records if r.get("cost_usd") is not None)
    cost_per_itt_correct = (
        total_cost / n_itt_correct if (cost_complete and n_itt_correct > 0) else None
    )

    return {
        "n_total": n_total,
        "n_valid": n_valid,
        "n_invalid": n_invalid,
        "valid_rate": round(n_valid / n_total, 4),
        "status_counts": status_counts,
        "itt_correct": n_itt_correct,
        "itt_accuracy": round(itt_acc, 4),
        "itt_accuracy_ci95": [round(itt_ci[0], 4), round(itt_ci[1], 4)],
        "complete_case_accuracy": round(cc_acc, 4),
        "complete_case_ci95": [round(cc_ci[0], 4), round(cc_ci[1], 4)],
        "selection_bias_gap_pp": round((cc_acc - itt_acc) * 100.0, 2),
        "kappa_itt": round(kappa_itt, 4),
        "kappa_complete_case": round(kappa_cc, 4),
        "itt_hallucination_recall": round(itt_halluc_recall, 4),
        "itt_clean_specificity": round(itt_clean_specificity, 4),
        "confusion_complete_case": cm_cc,
        "cost_attribution_complete": cost_complete,
        "completions_without_price": missing_price,
        "total_cost_usd": round(total_cost, 6),
        "cost_per_itt_correct_usd": (
            round(cost_per_itt_correct, 6) if cost_per_itt_correct is not None else None
        ),
    }


def exact_mcnemar(
    correct_a: list[bool],
    correct_b: list[bool],
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test on paired binary correctness indicators.

    Convention:
      - ``b`` = count where B is correct and A is wrong (gains for B over A)
      - ``c`` = count where A is correct and B is wrong (losses for B vs A)
      - ``delta_b_minus_a`` = (b - c) / N
    """
    if len(correct_a) != len(correct_b) or not correct_a:
        raise ValueError("correct_a and correct_b must have equal non-zero length.")
    n = len(correct_a)
    both_ok = sum(1 for a, b in zip(correct_a, correct_b, strict=True) if a and b)
    both_bad = sum(1 for a, b in zip(correct_a, correct_b, strict=True) if not a and not b)
    b = sum(1 for a, b_val in zip(correct_a, correct_b, strict=True) if (not a) and b_val)
    c = sum(1 for a, b_val in zip(correct_a, correct_b, strict=True) if a and (not b_val))
    n_disc = b + c
    p_value = 1.0 if n_disc == 0 else float(binomtest(min(b, c), n_disc, 0.5).pvalue)

    delta = (b - c) / n
    # Wald paired difference CI (using exact paired variance)
    se = math.sqrt(max(0.0, (b + c) / (n * n) - (delta * delta) / n))
    z = float(norm.ppf(1.0 - alpha / 2.0))
    ci_low = max(-1.0, delta - z * se)
    ci_high = min(1.0, delta + z * se)

    return {
        "n": n,
        "both_correct": both_ok,
        "both_wrong": both_bad,
        "b_only_second_correct": b,
        "c_only_first_correct": c,
        "n_discordant": n_disc,
        "discordant_rate": round(n_disc / n, 4),
        "delta_b_minus_a": round(delta, 4),
        "delta_pp": round(delta * 100.0, 2),
        "delta_ci95_pp": [round(ci_low * 100.0, 2), round(ci_high * 100.0, 2)],
        "p_value_exact": round(p_value, 6),
    }


def aa_reliability(
    preds_run1: list[bool | None],
    preds_run2: list[bool | None],
    correct_run1: list[bool],
    correct_run2: list[bool],
) -> dict[str, Any]:
    """Quantify run-to-run stochasticity on an A/A repeat of the same judge.

    Derives the analytical 95% null bound on ``|b - c|`` from the observed discordant
    rate ``p_disc`` under Binomial(n_disc, 0.5), rather than treating a single draw
    ``|b0 - c0|`` as an empirical noise band.
    """
    n = len(correct_run1)
    mcn = exact_mcnemar(correct_run1, correct_run2)
    n_disc = mcn["n_discordant"]
    # Exact analytical 95th percentile of |2*K - n_disc| where K ~ Binomial(n_disc, 0.5)
    if n_disc == 0:
        null_abs_diff_p95 = 0
        null_delta_pp_p95 = 0.0
    else:
        # Find smallest d such that P(|2K - n_disc| <= d) >= 0.95
        null_abs_diff_p95 = n_disc
        for d in range(0, n_disc + 1):
            # |2k - n_disc| <= d  <=>  (n_disc - d)/2 <= k <= (n_disc + d)/2
            lo = math.ceil((n_disc - d) / 2)
            hi = math.floor((n_disc + d) / 2)
            # Tail probability outside [lo, hi]
            if lo <= 0 and hi >= n_disc:
                cov = 1.0
            else:
                p_tail = 0.0
                if lo > 0:
                    p_tail += float(binomtest(lo - 1, n_disc, 0.5, alternative="less").pvalue)
                if hi < n_disc:
                    p_tail += float(binomtest(hi + 1, n_disc, 0.5, alternative="greater").pvalue)
                cov = 1.0 - p_tail
            if cov >= 0.95:
                null_abs_diff_p95 = d
                break
        null_delta_pp_p95 = round((null_abs_diff_p95 / n) * 100.0, 2)

    # Prediction-level flip rate (same verdict on run1 vs run2)
    pred_flips = sum(1 for p1, p2 in zip(preds_run1, preds_run2, strict=True) if p1 != p2)
    both_valid_pairs = [
        (bool(p1), bool(p2))
        for p1, p2 in zip(preds_run1, preds_run2, strict=True)
        if p1 is not None and p2 is not None
    ]
    kappa_aa = (
        cohens_kappa([x[0] for x in both_valid_pairs], [x[1] for x in both_valid_pairs])
        if both_valid_pairs
        else 0.0
    )

    return {
        "n": n,
        "prediction_flip_count": pred_flips,
        "prediction_flip_rate": round(pred_flips / n, 4),
        "test_retest_kappa": round(kappa_aa, 4),
        "correctness_discordant_count": n_disc,
        "correctness_discordant_rate": mcn["discordant_rate"],
        "observed_abs_b_minus_c": abs(mcn["b_only_second_correct"] - mcn["c_only_first_correct"]),
        "drift_p_value_exact": mcn["p_value_exact"],
        "analytical_null_p95_abs_diff": null_abs_diff_p95,
        "analytical_null_p95_delta_pp": null_delta_pp_p95,
    }


def bootstrap_kappa_curve(
    y_true: list[bool],
    y_pred: list[bool],
    sample_sizes: tuple[int, ...] = (30, 60, 100, 150, 300, 450),
    n_boot: int = 2000,
    seed: int = 20261216,
    strata: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Quantify Cohen's kappa estimation uncertainty as a function of human-anchor size n.

    For each ``n <= len(y_true)``, draws ``n_boot`` subsamples of size ``n`` (with
    replacement, stratified by task type if provided) and reports median, 95% CI, CI
    width, and the probability of an error >= 0.15 kappa points from the full-sample
    kappa. This directly answers: "How many human labels before you can trust an LLM judge?"
    """
    n_full = len(y_true)
    if n_full != len(y_pred) or n_full == 0:
        raise ValueError("y_true and y_pred must have equal non-zero length.")

    full_kappa = cohens_kappa(y_true, y_pred)
    y_t = np.asarray(y_true, dtype=bool)
    y_p = np.asarray(y_pred, dtype=bool)
    rng = np.random.default_rng(seed)

    strata_indices: dict[str, np.ndarray] | None = None
    if strata is not None:
        unique_strata = sorted(set(strata))
        strata_indices = {
            s: np.array([i for i, v in enumerate(strata) if v == s], dtype=int)
            for s in unique_strata
        }

    results: list[dict[str, Any]] = []
    for n in sample_sizes:
        if n > n_full:
            continue
        kappas = np.empty(n_boot, dtype=float)
        for b in range(n_boot):
            if strata_indices is not None:
                # Proportional stratified allocation across task types
                parts = []
                keys = list(strata_indices.keys())
                base = n // len(keys)
                rem = n % len(keys)
                for idx_k, k_name in enumerate(keys):
                    k_n = base + (1 if idx_k < rem else 0)
                    pool = strata_indices[k_name]
                    parts.append(rng.choice(pool, size=k_n, replace=True))
                idx = np.concatenate(parts)
            else:
                idx = rng.integers(0, n_full, size=n)

            sub_t = y_t[idx]
            sub_p = y_p[idx]
            tp = int(np.sum(sub_t & sub_p))
            tn = int(np.sum((~sub_t) & (~sub_p)))
            fp = int(np.sum((~sub_t) & sub_p))
            fn = int(np.sum(sub_t & (~sub_p)))
            po = (tp + tn) / n
            pe = ((tp + fn) / n) * ((tp + fp) / n) + ((tn + fp) / n) * ((tn + fn) / n)
            kappas[b] = 0.0 if abs(1.0 - pe) < 1e-12 else (po - pe) / (1.0 - pe)

        q025, q50, q975 = np.percentile(kappas, [2.5, 50.0, 97.5])
        prob_err_010 = float(np.mean(np.abs(kappas - full_kappa) >= 0.10))
        prob_err_015 = float(np.mean(np.abs(kappas - full_kappa) >= 0.15))
        results.append(
            {
                "n": n,
                "full_sample_kappa": round(full_kappa, 4),
                "bootstrap_median": round(float(q50), 4),
                "ci95_low": round(float(q025), 4),
                "ci95_high": round(float(q975), 4),
                "ci95_width": round(float(q975 - q025), 4),
                "prob_abs_error_ge_010": round(prob_err_010, 4),
                "prob_abs_error_ge_015": round(prob_err_015, 4),
            }
        )
    return results


def mcnemar_power_n(
    delta: float,
    p_disc: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Required paired sample size N for two-sided McNemar test (Connor 1987)."""
    if not (0.0 < delta < p_disc <= 1.0):
        raise ValueError("Require 0 < delta < p_disc <= 1.")
    z_alpha = float(norm.ppf(1.0 - alpha / 2.0))
    z_beta = float(norm.ppf(power))
    num = (z_alpha * math.sqrt(p_disc) + z_beta * math.sqrt(p_disc - delta * delta)) ** 2
    return math.ceil(num / (delta * delta))


def mcnemar_mde(
    n: int,
    p_disc: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> float:
    """Minimum detectable paired difference (delta) at sample size n and discordant rate p_disc."""
    if n <= 0 or not (0.0 < p_disc <= 1.0):
        raise ValueError("n must be > 0 and 0 < p_disc <= 1.")
    lo, hi = 1e-4, p_disc - 1e-4
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if mcnemar_power_n(mid, p_disc, alpha=alpha, power=power) <= n:
            hi = mid
        else:
            lo = mid
    return hi


def two_proportion_power_n_per_arm(
    p1: float,
    delta: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Required sample size per arm for an unpaired online two-proportion z-test."""
    p2 = p1 - delta
    if not (0.0 < p1 < 1.0 and 0.0 < p2 < 1.0 and delta > 0.0):
        raise ValueError("Invalid proportions or delta.")
    z_alpha = float(norm.ppf(1.0 - alpha / 2.0))
    z_beta = float(norm.ppf(power))
    p_bar = 0.5 * (p1 + p2)
    num = (
        z_alpha * math.sqrt(2.0 * p_bar * (1.0 - p_bar))
        + z_beta * math.sqrt(p1 * (1.0 - p1) + p2 * (1.0 - p2))
    ) ** 2
    return math.ceil(num / (delta * delta))


def power_first_report(
    *,
    baseline_rate: float,
    target_delta: float,
    daily_traffic_scenarios: tuple[int, ...] = (5, 25, 100, 500),
    arms: dict[str, dict[str, Any]],
    observed_n_per_arm: int | None = None,
    alpha: float = 0.05,
    target_power: float = 0.80,
) -> dict[str, Any]:
    """Build an online experiment sizing report where ``power`` strictly precedes ``arms``.

    Prevents readers from over-interpreting raw arm differences before checking whether
    the experiment has statistical power to detect the target effect.
    """
    req_per_arm = two_proportion_power_n_per_arm(
        baseline_rate, target_delta, alpha=alpha, power=target_power
    )
    req_total = 2 * req_per_arm
    is_powered = observed_n_per_arm is not None and observed_n_per_arm >= req_per_arm
    days_by_traffic = {
        f"{t}_traces_per_day": math.ceil(req_total / t) for t in daily_traffic_scenarios
    }
    return {
        "power": {
            "blocks_release": False,
            "is_powered": is_powered,
            "baseline_rate": round(baseline_rate, 4),
            "target_delta_pp": round(target_delta * 100.0, 2),
            "alpha": alpha,
            "target_power": target_power,
            "required_n_per_arm": req_per_arm,
            "required_n_total": req_total,
            "observed_n_per_arm": observed_n_per_arm,
            "days_required_by_daily_traffic": days_by_traffic,
        },
        "arms": arms,
    }
