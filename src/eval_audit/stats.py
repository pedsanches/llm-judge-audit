"""Statistical primitives for rigorous LLM-as-a-Judge evaluation audits.

Covers:
- Intention-to-treat (ITT) vs. complete-case metrics (invalid JSON, refusals,
  truncations, and API errors count as ITT errors; ITT kappa uses the 3-category
  schema {clean, hallucinated, invalid} with zero human mass on invalid).
- Exact two-sided McNemar test on paired binary outcomes + Newcombe (1998)
  Method 10 paired score confidence interval.
- Paired stratified subsampling without replacement for finite-sample kappa
  stability vs. human-anchor size n, plus separate N=450 stratified bootstrap CI
  for superpopulation inference.
- A/A test-retest diagnostics (flip rate with Clopper-Pearson CI and 95% upper
  bound, validity transitions, test-retest kappa, and conditional null bound).
- Exact two-sided binomial McNemar power / MDE enumeration and resilient
  power-first online experiment sizing reports.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import binom, norm

ITT_KAPPA_LABELS = ("clean", "hallucinated", "invalid")
BINARY_KAPPA_LABELS = ("clean", "hallucinated")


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


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact Clopper-Pearson two-sided confidence interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 1.0)
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (lo, hi)


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1 - alpha) upper confidence bound for a binomial proportion."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(beta_dist.ppf(1.0 - alpha, k + 1, n - k))


def encode_gold_labels(records: Sequence[dict[str, Any]]) -> list[str]:
    return ["hallucinated" if bool(r["gold"]) else "clean" for r in records]


def encode_itt_pred_labels(records: Sequence[dict[str, Any]]) -> list[str]:
    """Encode judge predictions into {clean, hallucinated, invalid} without fabricating from gold."""
    out: list[str] = []
    for r in records:
        if r["status"] == "valid" and r["pred"] is not None:
            out.append("hallucinated" if bool(r["pred"]) else "clean")
        else:
            out.append("invalid")
    return out


def cohens_kappa_multiclass(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] = ITT_KAPPA_LABELS,
) -> float | None:
    """Cohen's kappa over an explicit discrete label set.

    Returns ``None`` when ``1 - p_e <= 1e-12`` (degenerate marginals where Cohen's
    kappa is mathematically undefined, i.e., 0/0).
    """
    n = len(y_true)
    if n != len(y_pred) or n == 0:
        raise ValueError("y_true and y_pred must have equal non-zero length.")
    label_set = tuple(labels)
    true_counts = {c: 0 for c in label_set}
    pred_counts = {c: 0 for c in label_set}
    agree = 0
    for t, p in zip(y_true, y_pred, strict=True):
        if t not in true_counts or p not in pred_counts:
            raise ValueError(f"Unexpected label pair ({t!r}, {p!r}) outside {label_set}.")
        true_counts[t] += 1
        pred_counts[p] += 1
        if t == p:
            agree += 1
    po = agree / n
    pe = sum((true_counts[c] / n) * (pred_counts[c] / n) for c in label_set)
    if 1.0 - pe <= 1e-12:
        return None
    return (po - pe) / (1.0 - pe)


def cohens_kappa(y_true: Sequence[bool], y_pred: Sequence[bool]) -> float | None:
    """Binary Cohen's kappa (thin wrapper over ``cohens_kappa_multiclass``)."""
    t_str = ["hallucinated" if bool(v) else "clean" for v in y_true]
    p_str = ["hallucinated" if bool(v) else "clean" for v in y_pred]
    return cohens_kappa_multiclass(t_str, p_str, labels=BINARY_KAPPA_LABELS)


def confusion_counts(y_true: Sequence[bool], y_pred: Sequence[bool]) -> dict[str, int]:
    tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t and p)
    tn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if not t and not p)
    fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if not t and p)
    fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t and not p)
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def _round_opt(val: float | None, digits: int = 4) -> float | None:
    return None if val is None else round(val, digits)


def itt_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute ITT vs. complete-case accuracy, kappa, confusion matrix, and cost metrics.

    ITT kappa uses the 3-category label set ``{clean, hallucinated, invalid}`` with
    zero human mass on ``invalid``, so invalid outputs never agree with gold and
    never fabricate predictions from ground truth.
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

    itt_correct_flags = [
        (r["status"] == "valid" and r["pred"] is not None and bool(r["pred"]) == bool(r["gold"]))
        for r in records
    ]
    n_itt_correct = sum(itt_correct_flags)
    itt_acc = n_itt_correct / n_total
    itt_ci = wilson_ci(n_itt_correct, n_total)

    cc_correct = sum(1 for r in valid if bool(r["pred"]) == bool(r["gold"]))
    cc_acc: float | None = (cc_correct / n_valid) if n_valid > 0 else None
    cc_ci: list[float] | None = (
        [round(wilson_ci(cc_correct, n_valid)[0], 4), round(wilson_ci(cc_correct, n_valid)[1], 4)]
        if n_valid > 0
        else None
    )

    # 3-category ITT kappa across all cases (no prediction fabrication)
    itt_gold_str = encode_gold_labels(records)
    itt_pred_str = encode_itt_pred_labels(records)
    kappa_itt = cohens_kappa_multiclass(itt_gold_str, itt_pred_str, labels=ITT_KAPPA_LABELS)

    # Binary complete-case kappa among valid outputs
    cc_gold = [bool(r["gold"]) for r in valid]
    cc_pred = [bool(r["pred"]) for r in valid]
    kappa_cc = cohens_kappa(cc_gold, cc_pred) if n_valid > 0 else None
    cm_cc = (
        confusion_counts(cc_gold, cc_pred) if n_valid > 0 else {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
    )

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

    fence_wrapped_count = sum(1 for r in records if r.get("fence_wrapped") is True)

    return {
        "n_total": n_total,
        "n_valid": n_valid,
        "n_invalid": n_invalid,
        "valid_rate": round(n_valid / n_total, 4),
        "status_counts": dict(sorted(status_counts.items())),
        "fence_wrapped_count": fence_wrapped_count,
        "itt_correct": n_itt_correct,
        "itt_accuracy": round(itt_acc, 4),
        "itt_accuracy_exact": itt_acc,
        "itt_accuracy_ci95": [round(itt_ci[0], 4), round(itt_ci[1], 4)],
        "itt_accuracy_ci95_exact": [itt_ci[0], itt_ci[1]],
        "complete_case_accuracy": _round_opt(cc_acc, 4),
        "complete_case_ci95": cc_ci,
        "selection_bias_gap_pp": (
            round((cc_acc - itt_acc) * 100.0, 2) if cc_acc is not None else None
        ),
        "kappa_itt": _round_opt(kappa_itt, 4),
        "kappa_itt_exact": kappa_itt,
        "kappa_complete_case": _round_opt(kappa_cc, 4),
        "itt_hallucination_recall": round(itt_halluc_recall, 4),
        "itt_clean_specificity": round(itt_clean_specificity, 4),
        "confusion_complete_case": cm_cc,
        "cost_attribution_complete": cost_complete,
        "completions_without_price": missing_price,
        "total_cost_usd_exact": total_cost if cost_complete else None,
        "total_cost_usd": round(total_cost, 6) if cost_complete else None,
        "cost_per_itt_correct_usd_exact": cost_per_itt_correct,
        "cost_per_itt_correct_usd": (
            round(cost_per_itt_correct, 6) if cost_per_itt_correct is not None else None
        ),
    }


def newcombe_paired_ci(
    both_ok: int,
    only_second_ok: int,
    only_first_ok: int,
    both_bad: int,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Newcombe (1998) Method 10 paired score CI for ``delta = p_second - p_first``.

    Uses Wilson score intervals for the two correlated marginal proportions and the
    continuity-corrected empirical correlation phi. Never collapses to [0, 0] when
    ``b = c = 0``.
    """
    a = both_ok
    b = only_second_ok
    c = only_first_ok
    d = both_bad
    n = a + b + c + d
    if n <= 0:
        raise ValueError("Total paired count must be positive.")

    p1 = (a + c) / n
    p2 = (a + b) / n
    l1, u1 = wilson_ci(a + c, n, alpha=alpha)
    l2, u2 = wilson_ci(a + b, n, alpha=alpha)

    denom = math.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    if denom == 0.0:
        phi = 0.0
    else:
        num = a * d - b * c
        if num > 0:
            phi = max(0.0, num - n / 2.0) / denom
        else:
            phi = num / denom

    d_lo = math.sqrt(max(0.0, (p2 - l2) ** 2 - 2.0 * phi * (p2 - l2) * (u1 - p1) + (u1 - p1) ** 2))
    d_hi = math.sqrt(max(0.0, (u2 - p2) ** 2 - 2.0 * phi * (u2 - p2) * (p1 - l1) + (p1 - l1) ** 2))
    delta = p2 - p1
    return (max(-1.0, delta - d_lo), min(1.0, delta + d_hi))


def exact_mcnemar(
    correct_a: Sequence[bool],
    correct_b: Sequence[bool],
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test + Newcombe Method 10 paired score CI.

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
    if n_disc == 0:
        p_value = 1.0
    else:
        tail_num = 2 * sum(math.comb(n_disc, k) for k in range(min(b, c) + 1))
        denom = 1 << n_disc
        p_value = 1.0 if tail_num >= denom else tail_num / denom

    delta = (b - c) / n
    ci_low, ci_high = newcombe_paired_ci(both_ok, b, c, both_bad, alpha=alpha)

    return {
        "n": n,
        "both_correct": both_ok,
        "both_wrong": both_bad,
        "b_only_second_correct": b,
        "c_only_first_correct": c,
        "n_discordant": n_disc,
        "discordant_rate": round(n_disc / n, 4),
        "delta_exact": delta,
        "delta_b_minus_a": round(delta, 4),
        "delta_pp": round(delta * 100.0, 2),
        "delta_ci95_pp": [round(ci_low * 100.0, 2), round(ci_high * 100.0, 2)],
        "ci_method": "newcombe_method_10",
        "p_value_exact_unrounded": p_value,
        "p_value_exact": round(p_value, 6),
    }


def evaluate_promotion_decision(
    paired_strong_vs_cheap: dict[str, Any],
    *,
    min_delta: float = 0.03,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Evaluate the pre-registered A/B judge promotion rule using unrounded values.

    Promotes the strong judge iff ``delta_strong_minus_cheap >= min_delta`` AND
    two-sided exact McNemar ``p_value < alpha``.
    """
    delta_exact = float(paired_strong_vs_cheap["delta_exact"])
    p_exact = float(paired_strong_vs_cheap["p_value_exact_unrounded"])
    meets_delta = delta_exact >= min_delta
    meets_p = p_exact < alpha
    promote = meets_delta and meets_p
    return {
        "rule": f"delta_strong_minus_cheap >= {min_delta:.2f} AND p_value_exact < {alpha:.2f}",
        "delta_strong_minus_cheap_exact": delta_exact,
        "p_value_exact_unrounded": p_exact,
        "meets_delta_threshold": meets_delta,
        "meets_p_threshold": meets_p,
        "verdict": "promote_strong" if promote else "prefer_cheap",
    }


def aa_reliability(
    records_run1: Sequence[dict[str, Any]],
    records_run2: Sequence[dict[str, Any]],
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Diagnostic run-to-run stochasticity report on an A/A repeat of the same judge."""
    n = len(records_run1)
    if n != len(records_run2) or n == 0:
        raise ValueError("records_run1 and records_run2 must have equal non-zero length.")

    labels_r1 = encode_itt_pred_labels(records_run1)
    labels_r2 = encode_itt_pred_labels(records_run2)
    correct_r1 = [
        r["status"] == "valid" and r["pred"] is not None and bool(r["pred"]) == bool(r["gold"])
        for r in records_run1
    ]
    correct_r2 = [
        r["status"] == "valid" and r["pred"] is not None and bool(r["pred"]) == bool(r["gold"])
        for r in records_run2
    ]

    mcn = exact_mcnemar(correct_r1, correct_r2, alpha=alpha)
    n_disc = mcn["n_discordant"]

    # Conditional analytical 95th percentile of |2K - n_disc| where K ~ Binomial(n_disc, 0.5)
    if n_disc == 0:
        null_abs_diff_p95 = 0
        null_delta_pp_p95 = 0.0
    else:
        null_abs_diff_p95 = n_disc
        for d in range(0, n_disc + 1):
            lo = math.ceil((n_disc - d) / 2)
            hi = math.floor((n_disc + d) / 2)
            if lo <= 0 and hi >= n_disc:
                cov = 1.0
            else:
                p_tail = 0.0
                if lo > 0:
                    p_tail += float(binom.cdf(lo - 1, n_disc, 0.5))
                if hi < n_disc:
                    p_tail += float(binom.sf(hi, n_disc, 0.5))
                cov = 1.0 - p_tail
            if cov >= 1.0 - alpha:
                null_abs_diff_p95 = d
                break
        null_delta_pp_p95 = round((null_abs_diff_p95 / n) * 100.0, 2)

    pred_flips = sum(1 for a, b in zip(labels_r1, labels_r2, strict=True) if a != b)
    flip_ci = clopper_pearson_ci(pred_flips, n, alpha=alpha)
    flip_upper_95 = clopper_pearson_upper(pred_flips, n, alpha=alpha)

    both_valid = sum(
        1 for a, b in zip(labels_r1, labels_r2, strict=True) if a != "invalid" and b != "invalid"
    )
    both_invalid = sum(
        1 for a, b in zip(labels_r1, labels_r2, strict=True) if a == "invalid" and b == "invalid"
    )
    valid_to_invalid = sum(
        1 for a, b in zip(labels_r1, labels_r2, strict=True) if a != "invalid" and b == "invalid"
    )
    invalid_to_valid = sum(
        1 for a, b in zip(labels_r1, labels_r2, strict=True) if a == "invalid" and b != "invalid"
    )

    kappa_aa_itt = cohens_kappa_multiclass(labels_r1, labels_r2, labels=ITT_KAPPA_LABELS)
    bv_r1 = [
        a for a, b in zip(labels_r1, labels_r2, strict=True) if a != "invalid" and b != "invalid"
    ]
    bv_r2 = [
        b for a, b in zip(labels_r1, labels_r2, strict=True) if a != "invalid" and b != "invalid"
    ]
    kappa_aa_valid = (
        cohens_kappa_multiclass(bv_r1, bv_r2, labels=BINARY_KAPPA_LABELS) if bv_r1 else None
    )

    return {
        "n": n,
        "prediction_flip_count": pred_flips,
        "prediction_flip_rate": round(pred_flips / n, 4),
        "prediction_flip_rate_ci95": [round(flip_ci[0], 4), round(flip_ci[1], 4)],
        "prediction_flip_rate_upper95_onesided": round(flip_upper_95, 4),
        "validity_transitions": {
            "both_valid": both_valid,
            "both_invalid": both_invalid,
            "valid_to_invalid": valid_to_invalid,
            "invalid_to_valid": invalid_to_valid,
        },
        "test_retest_kappa_itt": _round_opt(kappa_aa_itt, 4),
        "test_retest_kappa_both_valid": _round_opt(kappa_aa_valid, 4),
        "correctness_discordant_count": n_disc,
        "correctness_discordant_rate": mcn["discordant_rate"],
        "accuracy_drift_pp": mcn["delta_pp"],
        "accuracy_drift_ci95_pp": mcn["delta_ci95_pp"],
        "observed_abs_b_minus_c": abs(mcn["b_only_second_correct"] - mcn["c_only_first_correct"]),
        "drift_p_value_exact": mcn["p_value_exact"],
        "conditional_null_p95_abs_diff": null_abs_diff_p95,
        "conditional_null_p95_delta_pp": null_delta_pp_p95,
    }


def _stratified_quotas(n: int, strata_indices: dict[str, np.ndarray]) -> dict[str, int]:
    keys = list(strata_indices.keys())
    k = len(keys)
    base = n // k
    rem = n % k
    quotas: dict[str, int] = {}
    for idx_k, name in enumerate(keys):
        q = base + (1 if idx_k < rem else 0)
        if q > len(strata_indices[name]):
            raise ValueError(
                f"Requested quota {q} for stratum '{name}' exceeds stratum size {len(strata_indices[name])}."
            )
        quotas[name] = q
    return quotas


def _draw_stratified_indices(
    rng: np.random.Generator,
    n: int,
    n_full: int,
    strata_indices: dict[str, np.ndarray] | None,
    *,
    replace: bool,
) -> np.ndarray:
    if strata_indices is not None:
        quotas = _stratified_quotas(n, strata_indices)
        parts = [
            rng.choice(strata_indices[k_name], size=quotas[k_name], replace=replace)
            for k_name in strata_indices
        ]
        return np.concatenate(parts)
    return rng.choice(n_full, size=n, replace=replace)


def subsampling_kappa_curve(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    sample_sizes: tuple[int, ...] = (30, 60, 90, 150, 225, 300),
    n_reps: int = 2000,
    seed: int = 20261216,
    strata: Sequence[str] | None = None,
    labels: Sequence[str] = ITT_KAPPA_LABELS,
) -> list[dict[str, Any]]:
    """Quantify finite-sample kappa stability via stratified subsampling WITHOUT replacement.

    Using a fixed seed and identical strata produces paired subsampled index sets across
    judges. Because sampling is without replacement, every subsample of size ``n`` contains
    ``n`` distinct source-disjoint human-labeled cases, and at ``n = len(y_true)`` error
    relative to ``full_sample_kappa`` is identically zero.
    """
    n_full = len(y_true)
    if n_full != len(y_pred) or n_full == 0:
        raise ValueError("y_true and y_pred must have equal non-zero length.")

    full_kappa = cohens_kappa_multiclass(y_true, y_pred, labels=labels)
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
        if n > n_full or n <= 0:
            continue
        quotas = _stratified_quotas(n, strata_indices) if strata_indices is not None else {"all": n}
        defined_kappas: list[float] = []
        n_undefined = 0
        for _ in range(n_reps):
            idx = _draw_stratified_indices(rng, n, n_full, strata_indices, replace=False)
            sub_t = [y_true[int(i)] for i in idx]
            sub_p = [y_pred[int(i)] for i in idx]
            k = cohens_kappa_multiclass(sub_t, sub_p, labels=labels)
            if k is None:
                n_undefined += 1
            else:
                defined_kappas.append(k)

        if defined_kappas:
            arr = np.asarray(defined_kappas, dtype=float)
            q025, q50, q975 = np.percentile(arr, [2.5, 50.0, 97.5])
            p_err_010 = (
                float(np.mean(np.abs(arr - full_kappa) >= 0.10)) if full_kappa is not None else None
            )
            p_err_015 = (
                float(np.mean(np.abs(arr - full_kappa) >= 0.15)) if full_kappa is not None else None
            )
        else:
            q025 = q50 = q975 = None
            p_err_010 = p_err_015 = None

        results.append(
            {
                "n": n,
                "sampling": "without_replacement",
                "task_quotas": quotas,
                "n_reps": n_reps,
                "n_defined_replicates": len(defined_kappas),
                "n_undefined_replicates": n_undefined,
                "full_sample_kappa": _round_opt(full_kappa, 4),
                "subsampling_median": _round_opt(float(q50), 4) if q50 is not None else None,
                "interval95_low": _round_opt(float(q025), 4) if q025 is not None else None,
                "interval95_high": _round_opt(float(q975), 4) if q975 is not None else None,
                "interval95_width": (
                    round(float(q975 - q025), 4)
                    if (q025 is not None and q975 is not None)
                    else None
                ),
                "prob_abs_error_ge_010": _round_opt(p_err_010, 4),
                "prob_abs_error_ge_015": _round_opt(p_err_015, 4),
            }
        )
    return results


def select_anchor_size(
    curve: Sequence[dict[str, Any]],
    *,
    max_prob_abs_error_015: float = 0.05,
) -> int | None:
    """Return smallest evaluated anchor size n with P(|kappa_n - kappa_full| >= 0.15) <= threshold."""
    for pt in sorted(curve, key=lambda x: int(x["n"])):
        prob = pt.get("prob_abs_error_ge_015")
        if prob is not None and float(prob) <= max_prob_abs_error_015:
            return int(pt["n"])
    return None


def stratified_bootstrap_kappa_ci(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    n_boot: int = 2000,
    seed: int = 20261216,
    strata: Sequence[str] | None = None,
    labels: Sequence[str] = ITT_KAPPA_LABELS,
) -> dict[str, Any]:
    """Stratified percentile bootstrap 95% CI at full N (with replacement) for new unseen cases."""
    n_full = len(y_true)
    if n_full != len(y_pred) or n_full == 0:
        raise ValueError("y_true and y_pred must have equal non-zero length.")

    full_kappa = cohens_kappa_multiclass(y_true, y_pred, labels=labels)
    rng = np.random.default_rng(seed)

    strata_indices: dict[str, np.ndarray] | None = None
    if strata is not None:
        unique_strata = sorted(set(strata))
        strata_indices = {
            s: np.array([i for i, v in enumerate(strata) if v == s], dtype=int)
            for s in unique_strata
        }

    defined_kappas: list[float] = []
    n_undefined = 0
    for _ in range(n_boot):
        idx = _draw_stratified_indices(rng, n_full, n_full, strata_indices, replace=True)
        sub_t = [y_true[int(i)] for i in idx]
        sub_p = [y_pred[int(i)] for i in idx]
        k = cohens_kappa_multiclass(sub_t, sub_p, labels=labels)
        if k is None:
            n_undefined += 1
        else:
            defined_kappas.append(k)

    if defined_kappas:
        arr = np.asarray(defined_kappas, dtype=float)
        q025, q50, q975 = np.percentile(arr, [2.5, 50.0, 97.5])
    else:
        q025 = q50 = q975 = None

    return {
        "n": n_full,
        "sampling": "stratified_bootstrap_with_replacement",
        "n_boot": n_boot,
        "n_defined_replicates": len(defined_kappas),
        "n_undefined_replicates": n_undefined,
        "point_estimate_kappa": _round_opt(full_kappa, 4),
        "bootstrap_median": _round_opt(float(q50), 4) if q50 is not None else None,
        "ci95_low": _round_opt(float(q025), 4) if q025 is not None else None,
        "ci95_high": _round_opt(float(q975), 4) if q975 is not None else None,
        "ci95_width": (
            round(float(q975 - q025), 4) if (q025 is not None and q975 is not None) else None
        ),
    }


def mcnemar_exact_power(
    n: int,
    p_disc: float,
    delta: float,
    alpha: float = 0.05,
) -> float:
    """Exact unconditional power of the two-sided exact binomial McNemar test.

    Enumerates over ``D ~ Binomial(n, p_disc)`` and conditional on ``D = d`` uses
    ``B | D=d ~ Binomial(d, (1 + delta / p_disc) / 2)``.
    """
    if n <= 0:
        raise ValueError("n must be > 0.")
    if not (0.0 < delta <= p_disc <= 1.0):
        raise ValueError("Require 0 < delta <= p_disc <= 1.")
    q = 0.5 * (1.0 + delta / p_disc)
    d_vals = np.arange(1, n + 1)
    pmf_d = binom.pmf(d_vals, n, p_disc)
    total_power = 0.0
    for d_np, p_d in zip(d_vals, pmf_d, strict=True):
        if p_d < 1e-15:
            continue
        d = int(d_np)
        if 2.0 * float(binom.cdf(0, d, 0.5)) >= alpha:
            continue
        lo, hi = 0, (d - 1) // 2
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if 2.0 * float(binom.cdf(mid, d, 0.5)) < alpha:
                lo = mid
            else:
                hi = mid - 1
        k_crit = lo
        p_rej = float(binom.cdf(k_crit, d, q) + binom.sf(d - k_crit - 1, d, q))
        total_power += float(p_d) * p_rej
    return total_power


def mcnemar_power_n(
    delta: float,
    p_disc: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Exact minimum paired N achieving target power under the two-sided exact McNemar test."""
    if not (0.0 < delta <= p_disc <= 1.0):
        raise ValueError("Require 0 < delta <= p_disc <= 1.")
    # Start near Connor normal approximation for fast bracketing, then search exact power
    z_a = float(norm.ppf(1.0 - alpha / 2.0))
    z_b = float(norm.ppf(power))
    n_approx = max(
        1,
        math.ceil(
            (z_a * math.sqrt(p_disc) + z_b * math.sqrt(max(0.0, p_disc - delta * delta))) ** 2
            / (delta * delta)
        ),
    )
    lo = max(1, int(n_approx * 0.5))
    hi = max(lo + 10, int(n_approx * 1.5))
    while mcnemar_exact_power(hi, p_disc, delta, alpha=alpha) < power:
        lo = hi
        hi *= 2
    while lo > 1 and mcnemar_exact_power(lo, p_disc, delta, alpha=alpha) >= power:
        hi = lo
        lo = max(1, lo // 2)
    while lo < hi:
        mid = (lo + hi) // 2
        if mcnemar_exact_power(mid, p_disc, delta, alpha=alpha) >= power:
            hi = mid
        else:
            lo = mid + 1
    return lo


def mcnemar_mde(
    n: int,
    p_disc: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> float | None:
    """Exact minimum detectable paired difference (delta) at (n, p_disc), or None if unreachable."""
    if n <= 0 or not (0.0 < p_disc <= 1.0):
        raise ValueError("n must be > 0 and 0 < p_disc <= 1.")
    if mcnemar_exact_power(n, p_disc, p_disc, alpha=alpha) < power:
        return None
    lo, hi = 1e-6, p_disc
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        if mcnemar_exact_power(n, p_disc, mid, alpha=alpha) >= power:
            hi = mid
        else:
            lo = mid
    return hi


def two_proportion_power_n_per_arm(
    p1: float,
    delta: float,
    alpha: float = 0.05,
    power: float = 0.80,
    *,
    direction: str = "drop",
) -> int:
    """Required sample size per arm for an unpaired online two-proportion z-test.

    ``direction="drop"`` tests ``p2 = p1 - delta``; ``direction="gain"`` tests ``p2 = p1 + delta``.
    """
    if direction == "drop":
        p2 = p1 - delta
    elif direction == "gain":
        p2 = p1 + delta
    else:
        raise ValueError(f"Unsupported direction {direction!r}; expected 'drop' or 'gain'.")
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
    daily_traffic_scenarios: tuple[int, ...] = (10, 50, 200, 1000),
    arms: dict[str, dict[str, Any]],
    observed_n_per_arm: int | None = None,
    alpha: float = 0.05,
    target_power: float = 0.80,
) -> dict[str, Any]:
    """Build an online experiment sizing report where ``power`` strictly precedes ``arms``.

    Computes required sample size for both a ``-delta`` drop (primary conservative
    regression guard when ``baseline_rate > 0.5``) and a ``+delta`` gain, returning
    ``status: "unavailable"`` cleanly if the primary direction is infeasible.
    """
    p2_drop = baseline_rate - target_delta
    if not (0.0 < baseline_rate < 1.0 and 0.0 < p2_drop < 1.0 and target_delta > 0.0):
        return {
            "power": {
                "status": "unavailable",
                "reason": (
                    f"Infeasible two-proportion sizing for baseline_rate={baseline_rate:.4f} "
                    f"and target_delta={target_delta:.4f}."
                ),
                "blocks_release": False,
                "is_powered": False,
                "baseline_rate": round(baseline_rate, 4),
                "target_delta_pp": round(target_delta * 100.0, 2),
                "alpha": alpha,
                "target_power": target_power,
                "required_n_per_arm": None,
                "required_n_total": None,
                "gain_required_n_per_arm": None,
                "gain_required_n_total": None,
                "observed_n_per_arm": observed_n_per_arm,
                "days_required_by_daily_traffic": None,
            },
            "arms": arms,
        }

    req_per_arm = two_proportion_power_n_per_arm(
        baseline_rate, target_delta, alpha=alpha, power=target_power, direction="drop"
    )
    req_total = 2 * req_per_arm
    p2_gain = baseline_rate + target_delta
    gain_per_arm = (
        two_proportion_power_n_per_arm(
            baseline_rate, target_delta, alpha=alpha, power=target_power, direction="gain"
        )
        if 0.0 < p2_gain < 1.0
        else None
    )
    gain_total = (2 * gain_per_arm) if gain_per_arm is not None else None
    is_powered = observed_n_per_arm is not None and observed_n_per_arm >= req_per_arm
    days_by_traffic = {
        f"{t}_traces_per_day": math.ceil(req_total / t) for t in daily_traffic_scenarios
    }
    return {
        "power": {
            "status": "available",
            "primary_direction": "drop",
            "blocks_release": False,
            "is_powered": is_powered,
            "baseline_rate": round(baseline_rate, 4),
            "target_delta_pp": round(target_delta * 100.0, 2),
            "alpha": alpha,
            "target_power": target_power,
            "required_n_per_arm": req_per_arm,
            "required_n_total": req_total,
            "gain_required_n_per_arm": gain_per_arm,
            "gain_required_n_total": gain_total,
            "observed_n_per_arm": observed_n_per_arm,
            "days_required_by_daily_traffic": days_by_traffic,
        },
        "arms": arms,
    }
