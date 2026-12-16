"""Generate artifacts/results.json, publication figures, and verify README sync (100% offline)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")

from eval_audit.data import load_manifest, sha256_case_metadata
from eval_audit.pricing import assert_no_self_judging, estimate_cost_usd
from eval_audit.stats import (
    aa_reliability,
    encode_gold_labels,
    encode_itt_pred_labels,
    evaluate_promotion_decision,
    exact_mcnemar,
    itt_summary,
    mcnemar_mde,
    mcnemar_power_n,
    power_first_report,
    select_anchor_size,
    stratified_bootstrap_kappa_ci,
    subsampling_kappa_curve,
)

README_START_MARKER = "<!-- RESULTS:START -->"
README_END_MARKER = "<!-- RESULTS:END -->"
SUBSAMPLE_SIZES = (30, 60, 90, 150, 225, 300)
EXPECTED_LEXICAL_MODEL = "lexical-novelty-baseline"
EXPECTED_CHEAP_MODEL = "bedrock/zai.glm-4.7-flash"
EXPECTED_STRONG_MODEL = "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0"
ALLOWED_STATUSES = frozenset({"valid", "parse_error", "api_error", "refusal", "truncated"})


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _itt_correct_flags(records: list[dict[str, Any]]) -> list[bool]:
    return [
        r["status"] == "valid" and r["pred"] is not None and bool(r["pred"]) == bool(r["gold"])
        for r in records
    ]


def _validate_runs_against_manifest(
    loaded: dict[str, list[dict[str, Any]]],
    manifest: dict[str, Any],
    *,
    expected_cheap_model: str = EXPECTED_CHEAP_MODEL,
    expected_strong_model: str = EXPECTED_STRONG_MODEL,
) -> tuple[str, str]:
    """Enforce manifest ID/metadata integrity, strict types, exact arm models, cost, and A/A identity."""
    test_spec = manifest["splits"]["test"]
    expected_ids = sorted(str(i) for i in test_spec["ids"])
    expected_meta_hash = test_spec.get("case_metadata_sha256")
    if not isinstance(expected_meta_hash, str) or not expected_meta_hash.strip():
        raise ValueError(
            "Manifest missing required 'case_metadata_sha256' for test split verification."
        )

    for name, rows in loaded.items():
        ids = [str(r["id"]) for r in rows]
        if len(ids) != test_spec["n"] or ids != expected_ids:
            raise ValueError(
                f"Run '{name}' IDs do not match frozen manifest test split "
                f"(expected {test_spec['n']} official IDs, got {len(ids)})."
            )
        for r in rows:
            if type(r.get("gold")) is not bool:
                raise ValueError(
                    f"Run '{name}' record {r.get('id')} has non-bool gold: {r.get('gold')!r}."
                )
            st = r.get("status")
            if st not in ALLOWED_STATUSES:
                raise ValueError(f"Run '{name}' record {r.get('id')} has invalid status: {st!r}.")
            pred = r.get("pred")
            if st == "valid":
                if type(pred) is not bool:
                    raise ValueError(
                        f"Run '{name}' record {r.get('id')} has status='valid' with non-bool pred: {pred!r}."
                    )
            elif pred is not None:
                raise ValueError(
                    f"Run '{name}' record {r.get('id')} has status={st!r} with non-None pred: {pred!r}."
                )

        actual_meta_hash = sha256_case_metadata(rows)
        if actual_meta_hash != expected_meta_hash:
            raise ValueError(
                f"Run '{name}' case metadata/gold hash mismatch vs manifest: "
                f"expected {expected_meta_hash}, got {actual_meta_hash}."
            )

    def single_field(name: str, field: str) -> str:
        vals = {str(r.get(field, "")) for r in loaded[name]}
        if len(vals) != 1 or "" in vals:
            raise ValueError(
                f"Run '{name}' must have a single non-empty '{field}', got {sorted(vals)}."
            )
        return next(iter(vals))

    lex_model = single_field("lexical_baseline", "model")
    if lex_model != EXPECTED_LEXICAL_MODEL:
        raise ValueError(f"Unexpected lexical_baseline model: {lex_model!r}")

    cheap_m1 = single_field("cheap_run1", "model")
    cheap_m2 = single_field("cheap_run2", "model")
    if cheap_m1 != expected_cheap_model or cheap_m2 != expected_cheap_model:
        raise ValueError(
            f"Cheap arm model mismatch: got ({cheap_m1!r}, {cheap_m2!r}), "
            f"expected {expected_cheap_model!r}."
        )

    strong_m1 = single_field("strong_run1", "model")
    strong_m2 = single_field("strong_run2", "model")
    if strong_m1 != expected_strong_model or strong_m2 != expected_strong_model:
        raise ValueError(
            f"Strong arm model mismatch: got ({strong_m1!r}, {strong_m2!r}), "
            f"expected {expected_strong_model!r}."
        )

    generators = {str(r["generator_model"]) for r in loaded["cheap_run1"]}
    assert_no_self_judging(cheap_m1, generators)
    assert_no_self_judging(strong_m1, generators)

    # Enforce distinct eval_id between A/A repeats so run1 cannot be copied as run2
    cheap_e1 = single_field("cheap_run1", "eval_id")
    cheap_e2 = single_field("cheap_run2", "eval_id")
    if cheap_e1 == cheap_e2:
        raise ValueError(f"cheap_run1 and cheap_run2 share identical eval_id ({cheap_e1}).")

    strong_e1 = single_field("strong_run1", "eval_id")
    strong_e2 = single_field("strong_run2", "eval_id")
    if strong_e1 == strong_e2:
        raise ValueError(f"strong_run1 and strong_run2 share identical eval_id ({strong_e1}).")

    # Verify stored per-record cost against recomputed token cost (prevents tampered costs)
    for name in ("lexical_baseline", "cheap_run1", "cheap_run2", "strong_run1", "strong_run2"):
        for r in loaded[name]:
            if name == "lexical_baseline":
                if r.get("cost_usd") != 0.0:
                    raise ValueError(
                        f"Lexical baseline record {r['id']} has non-zero cost_usd={r.get('cost_usd')!r}."
                    )
                continue
            expected_cost = estimate_cost_usd(
                str(r["model"]),
                r.get("input_tokens"),
                r.get("output_tokens"),
                input_tokens_cache_read=r.get("input_tokens_cache_read"),
                input_tokens_cache_write=r.get("input_tokens_cache_write"),
            )
            stored_cost = r.get("cost_usd")
            if expected_cost is None:
                if stored_cost is not None:
                    raise ValueError(
                        f"Run '{name}' record {r['id']} has stored cost_usd={stored_cost!r} "
                        "but recomputed cost is unavailable (None)."
                    )
            else:
                if stored_cost is None or abs(float(stored_cost) - expected_cost) > 1e-6:
                    raise ValueError(
                        f"Run '{name}' record {r['id']} cost_usd mismatch: stored={stored_cost!r}, "
                        f"recomputed={expected_cost:.8f} from tokens."
                    )
                # Use exact unrounded recomputed cost in downstream aggregations
                r["cost_usd"] = expected_cost

    return cheap_m1, strong_m1


def build_results(repo_root: Path) -> dict[str, Any]:
    """Compute all metrics from frozen sanitized runs in artifacts/runs/ (100% offline)."""
    runs_dir = repo_root / "artifacts" / "runs"
    manifest = load_manifest(repo_root)

    run_files = {
        "lexical_baseline": runs_dir / "test_lexical_baseline.jsonl",
        "cheap_run1": runs_dir / "test_cheap_run1.jsonl",
        "cheap_run2": runs_dir / "test_cheap_run2.jsonl",
        "strong_run1": runs_dir / "test_strong_run1.jsonl",
        "strong_run2": runs_dir / "test_strong_run2.jsonl",
    }
    missing = [k for k, p in run_files.items() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing sanitized run files in {runs_dir}: {missing}")

    loaded = {k: sorted(_load_jsonl(p), key=lambda r: str(r["id"])) for k, p in run_files.items()}
    cheap_model, strong_model = _validate_runs_against_manifest(loaded, manifest)

    n_test = len(loaded["cheap_run1"])
    gold_labels = encode_gold_labels(loaded["cheap_run1"])
    strata = [str(r["task_type"]) for r in loaded["cheap_run1"]]
    task_names = sorted(set(strata))

    summaries = {k: itt_summary(rows) for k, rows in loaded.items()}

    # Task-type breakdown for run1 of each judge + lexical baseline
    by_task: dict[str, dict[str, Any]] = {}
    for arm_name in ("lexical_baseline", "cheap_run1", "strong_run1"):
        arm_by_task: dict[str, Any] = {}
        for tt in task_names:
            sub = [r for r in loaded[arm_name] if r["task_type"] == tt]
            arm_by_task[tt] = itt_summary(sub)
        by_task[arm_name] = arm_by_task

    # Paired comparisons (overall ITT correctness)
    paired_strong_vs_cheap = exact_mcnemar(
        _itt_correct_flags(loaded["cheap_run1"]),
        _itt_correct_flags(loaded["strong_run1"]),
    )
    paired_cheap_vs_lexical = exact_mcnemar(
        _itt_correct_flags(loaded["lexical_baseline"]),
        _itt_correct_flags(loaded["cheap_run1"]),
    )
    paired_strong_vs_lexical = exact_mcnemar(
        _itt_correct_flags(loaded["lexical_baseline"]),
        _itt_correct_flags(loaded["strong_run1"]),
    )

    # Paired comparisons stratified within each RAGTruth task type
    paired_by_task: dict[str, dict[str, Any]] = {}
    for tt in task_names:
        sub_lex = [r for r in loaded["lexical_baseline"] if r["task_type"] == tt]
        sub_ch = [r for r in loaded["cheap_run1"] if r["task_type"] == tt]
        sub_st = [r for r in loaded["strong_run1"] if r["task_type"] == tt]
        paired_by_task[tt] = {
            "strong_vs_cheap": exact_mcnemar(
                _itt_correct_flags(sub_ch), _itt_correct_flags(sub_st)
            ),
            "cheap_vs_lexical": exact_mcnemar(
                _itt_correct_flags(sub_lex), _itt_correct_flags(sub_ch)
            ),
            "strong_vs_lexical": exact_mcnemar(
                _itt_correct_flags(sub_lex), _itt_correct_flags(sub_st)
            ),
        }

    decision = evaluate_promotion_decision(paired_strong_vs_cheap, min_delta=0.03, alpha=0.05)

    # A/A diagnostics for both judges
    aa_cheap = aa_reliability(loaded["cheap_run1"], loaded["cheap_run2"])
    aa_strong = aa_reliability(loaded["strong_run1"], loaded["strong_run2"])

    # Primary endpoint 1: paired stratified subsampling WITHOUT replacement + separate N=450 bootstrap CI
    sample_sizes = tuple(s for s in SUBSAMPLE_SIZES if s < n_test)
    kappa_curve_cheap = subsampling_kappa_curve(
        gold_labels,
        encode_itt_pred_labels(loaded["cheap_run1"]),
        sample_sizes=sample_sizes,
        strata=strata,
    )
    kappa_curve_strong = subsampling_kappa_curve(
        gold_labels,
        encode_itt_pred_labels(loaded["strong_run1"]),
        sample_sizes=sample_sizes,
        strata=strata,
    )
    anchor_selection = {
        "criterion": "smallest evaluated n with P(|kappa_n - kappa_full| >= 0.15) <= 0.05",
        "cheap_judge_min_n": select_anchor_size(kappa_curve_cheap, max_prob_abs_error_015=0.05),
        "strong_judge_min_n": select_anchor_size(kappa_curve_strong, max_prob_abs_error_015=0.05),
    }

    kappa_boot_full = {
        "cheap_judge": stratified_bootstrap_kappa_ci(
            gold_labels, encode_itt_pred_labels(loaded["cheap_run1"]), strata=strata
        ),
        "strong_judge": stratified_bootstrap_kappa_ci(
            gold_labels, encode_itt_pred_labels(loaded["strong_run1"]), strata=strata
        ),
    }

    # Cost ratio (strong / cheap per ITT-correct case, computed from exact unrounded costs)
    c_cheap = summaries["cheap_run1"]["cost_per_itt_correct_usd_exact"]
    c_strong = summaries["strong_run1"]["cost_per_itt_correct_usd_exact"]
    cost_ratio = round(c_strong / c_cheap, 2) if (c_cheap and c_strong) else None

    # Power-first online experiment sizing report (resilient to boundary rates)
    online_power = power_first_report(
        baseline_rate=summaries["strong_run1"]["itt_accuracy_exact"],
        target_delta=0.05,
        daily_traffic_scenarios=(10, 50, 200, 1000),
        arms={
            "cheap_judge": {
                "model": cheap_model,
                "itt_accuracy": summaries["cheap_run1"]["itt_accuracy"],
                "itt_accuracy_ci95": summaries["cheap_run1"]["itt_accuracy_ci95"],
            },
            "strong_judge": {
                "model": strong_model,
                "itt_accuracy": summaries["strong_run1"]["itt_accuracy"],
                "itt_accuracy_ci95": summaries["strong_run1"]["itt_accuracy_ci95"],
            },
        },
        observed_n_per_arm=None,
    )

    # Exact binomial McNemar offline power sensitivity at N=n_test
    mde_015 = mcnemar_mde(n_test, 0.15)
    mde_020 = mcnemar_mde(n_test, 0.20)
    obs_pdisc = paired_strong_vs_cheap["discordant_rate"]
    mde_obs = mcnemar_mde(n_test, obs_pdisc) if obs_pdisc > 0 else None
    offline_power = {
        "method": "exact_two_sided_binomial_mcnemar_enumeration",
        "n_test": n_test,
        "alpha": 0.05,
        "target_power": 0.80,
        "mde_at_pdisc_015_pp": round(mde_015 * 100.0, 2) if mde_015 is not None else None,
        "mde_at_pdisc_020_pp": round(mde_020 * 100.0, 2) if mde_020 is not None else None,
        "mde_at_observed_pdisc_pp": round(mde_obs * 100.0, 2) if mde_obs is not None else None,
        "required_n_for_5pp_at_pdisc_020": mcnemar_power_n(0.05, 0.20),
    }

    dev_baseline_path = runs_dir / "dev_lexical_tuning.json"
    dev_lexical = (
        json.loads(dev_baseline_path.read_text("utf-8")) if dev_baseline_path.exists() else None
    )

    results = {
        "dataset": {
            "name": "ParticleMedia/RAGTruth",
            "upstream_commit": manifest["upstream"]["commit"],
            "test_n": n_test,
            "test_unique_sources": manifest["splits"]["test"]["unique_sources"],
            "test_sha256": manifest["splits"]["test"]["sha256"],
            "test_case_metadata_sha256": manifest["splits"]["test"].get("case_metadata_sha256"),
            "test_hallucinated_rate": manifest["splits"]["test"]["hallucinated_rate"],
        },
        "models": {
            "cheap_judge": cheap_model,
            "strong_judge": strong_model,
            "run_eval_ids": {
                k: loaded[k][0].get("eval_id")
                for k in ("cheap_run1", "cheap_run2", "strong_run1", "strong_run2")
            },
        },
        "dev_lexical_tuning": dev_lexical,
        "summaries": summaries,
        "by_task": by_task,
        "paired_comparisons": {
            "strong_vs_cheap": paired_strong_vs_cheap,
            "cheap_vs_lexical": paired_cheap_vs_lexical,
            "strong_vs_lexical": paired_strong_vs_lexical,
        },
        "paired_comparisons_by_task": paired_by_task,
        "promotion_decision": decision,
        "cost_ratio_strong_over_cheap": cost_ratio,
        "aa_reliability": {
            "cheap_judge": aa_cheap,
            "strong_judge": aa_strong,
        },
        "kappa_subsampling_curve": {
            "cheap_judge": kappa_curve_cheap,
            "strong_judge": kappa_curve_strong,
            "anchor_selection": anchor_selection,
        },
        "kappa_full_bootstrap_ci": kappa_boot_full,
        "offline_power": offline_power,
        "online_power_first_report": online_power,
    }

    out_path = repo_root / "artifacts" / "results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return results


def generate_figures(repo_root: Path, results: dict[str, Any]) -> list[Path]:
    """Generate two publication-grade figures directly from artifacts/results.json."""
    art_dir = repo_root / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )

    # Figure 1: Paired stratified subsampling without replacement + N=450 bootstrap CI
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6), dpi=180)
    curves = [
        ("cheap_judge", "GLM-4.7-flash (cheap)", "#1f77b4", -4.0),
        ("strong_judge", "Claude Haiku 4.5 (strong)", "#d95f02", +4.0),
    ]
    n_test = results["dataset"]["test_n"]
    for key, label, color, offset in curves:
        pts = [
            p
            for p in results["kappa_subsampling_curve"][key]
            if p["subsampling_median"] is not None
        ]
        ns = [p["n"] + offset for p in pts]
        meds = [p["subsampling_median"] for p in pts]
        lo = [p["subsampling_median"] - p["interval95_low"] for p in pts]
        hi = [p["interval95_high"] - p["subsampling_median"] for p in pts]
        ax1.errorbar(
            ns,
            meds,
            yerr=[lo, hi],
            fmt="o-",
            capsize=4,
            color=color,
            linewidth=1.8,
            label=f"{label} (subsampling)",
        )
        # Plot separate N=450 superpopulation bootstrap CI at x = n_test
        boot = results["kappa_full_bootstrap_ci"][key]
        if boot["point_estimate_kappa"] is not None and boot["ci95_low"] is not None:
            ax1.errorbar(
                [n_test + offset],
                [boot["point_estimate_kappa"]],
                yerr=[
                    [boot["point_estimate_kappa"] - boot["ci95_low"]],
                    [boot["ci95_high"] - boot["point_estimate_kappa"]],
                ],
                fmt="D",
                markersize=7,
                capsize=4,
                color=color,
                markerfacecolor="white",
                markeredgewidth=1.8,
                label=f"{label} (N={n_test} bootstrap 95% CI)",
            )

        probs = [
            (p["prob_abs_error_ge_015"] * 100.0) if p["prob_abs_error_ge_015"] is not None else 0.0
            for p in pts
        ]
        ax2.plot([p["n"] for p in pts], probs, "s-", color=color, linewidth=2.0, label=label)

    ax1.axhline(0.0, color="#666666", linestyle="--", linewidth=0.9)
    ax1.axvline(360, color="#cccccc", linestyle=":", linewidth=1.0)
    ax1.set_title("Subsampling 95% interval (without replacement) & full-N bootstrap CI")
    ax1.set_xlabel("Distinct human-labeled cases (n)")
    ax1.set_ylabel("3-category ITT Cohen's κ")
    ax1.set_xticks([30, 60, 90, 150, 225, 300, n_test])
    ax1.set_ylim(-0.08, 1.0)
    ax1.legend(
        frameon=True,
        facecolor="white",
        edgecolor="#e0e0e0",
        framealpha=0.95,
        fontsize=7.8,
        loc="lower right",
        bbox_to_anchor=(0.99, 0.08),
    )

    ax2.axhline(5.0, color="#b2182b", linestyle="--", linewidth=1.2, label="5% risk threshold")
    ax2.set_title("Risk of misestimating full-sample κ by ≥ 0.15")
    ax2.set_xlabel("Distinct human-labeled cases (n)")
    ax2.set_ylabel("P(|κ_n − κ_full| ≥ 0.15) (%)")
    ax2.set_xticks([30, 60, 90, 150, 225, 300])
    ax2.set_ylim(-2.0, 65.0)
    ax2.legend(frameon=False, fontsize=8.5, loc="upper right")

    fig.tight_layout()
    fig1_path = art_dir / "fig1_kappa_sample_size.png"
    fig.savefig(fig1_path, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Judge accuracy (ITT) by task type + Cost vs Accuracy frontier
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6), dpi=180)
    tasks = ["Data2txt", "QA", "Summary"]
    x = list(range(len(tasks)))
    w = 0.25
    bars_spec = [
        ("lexical_baseline", "Lexical baseline (zero-LLM)", "#888888", -w),
        ("cheap_run1", "GLM-4.7-flash", "#1f77b4", 0.0),
        ("strong_run1", "Claude Haiku 4.5", "#d95f02", +w),
    ]
    for arm_key, label, color, shift in bars_spec:
        vals = [results["by_task"][arm_key][t]["itt_accuracy"] * 100.0 for t in tasks]
        errs_lo = [
            (
                results["by_task"][arm_key][t]["itt_accuracy"]
                - results["by_task"][arm_key][t]["itt_accuracy_ci95"][0]
            )
            * 100.0
            for t in tasks
        ]
        errs_hi = [
            (
                results["by_task"][arm_key][t]["itt_accuracy_ci95"][1]
                - results["by_task"][arm_key][t]["itt_accuracy"]
            )
            * 100.0
            for t in tasks
        ]
        ax1.bar(
            [xi + shift for xi in x],
            vals,
            width=w,
            yerr=[errs_lo, errs_hi],
            capsize=3,
            color=color,
            alpha=0.9,
            label=label,
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(tasks)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("ITT accuracy (%) with 95% Wilson CI")
    ax1.set_title("Hallucination-judge accuracy across RAGTruth task types")
    ax1.legend(frameon=False, fontsize=8.3, loc="upper center", ncol=2)

    # Right panel: preserve unavailable cost (never coerce None to $0)
    arm_points = [
        ("lexical_baseline", "Lexical baseline", "#888888"),
        ("cheap_run1", "GLM-4.7-flash", "#1f77b4"),
        ("strong_run1", "Claude Haiku 4.5", "#d95f02"),
    ]
    plotted_costs: list[float] = []
    missing_cost_labels: list[str] = []
    for arm_key, label, color in arm_points:
        s = results["summaries"][arm_key]
        raw_cost = s.get("cost_per_itt_correct_usd_exact", s["cost_per_itt_correct_usd"])
        if raw_cost is None:
            missing_cost_labels.append(label.replace("\n", " "))
            continue
        cost_1k = raw_cost * 1000.0
        plotted_costs.append(cost_1k)
        acc = s["itt_accuracy_exact"] * 100.0
        ci_exact = s.get("itt_accuracy_ci95_exact", s["itt_accuracy_ci95"])
        lo = (s["itt_accuracy_exact"] - ci_exact[0]) * 100.0
        hi = (ci_exact[1] - s["itt_accuracy_exact"]) * 100.0
        ax2.errorbar(
            [cost_1k],
            [acc],
            yerr=[[lo], [hi]],
            fmt="o",
            markersize=9,
            capsize=4,
            color=color,
            label=label,
        )
        ax2.annotate(
            f"{label}\n({acc:.1f}%, ${cost_1k:.2f}/1k)",
            (cost_1k, acc),
            textcoords="offset points",
            xytext=(8, -6),
            fontsize=8.5,
        )
    if missing_cost_labels:
        ax2.text(
            0.03,
            0.05,
            f"Cost unavailable (omitted): {', '.join(missing_cost_labels)}",
            transform=ax2.transAxes,
            fontsize=8.5,
            color="#b2182b",
        )
    ax2.set_xlabel("Cost per 1,000 ITT-correct verdicts (USD)")
    ax2.set_ylabel("Overall ITT accuracy (%)")
    ax2.set_title(f"Quality vs. cost frontier (N = {n_test} source-disjoint cases)")
    ax2.set_ylim(45, 95)
    max_x = max(plotted_costs) if plotted_costs else 1.0
    ax2.set_xlim(-0.15, max(1.0, max_x * 1.48))

    fig.tight_layout()
    fig2_path = art_dir / "fig2_judge_comparison.png"
    fig.savefig(fig2_path, bbox_inches="tight")
    plt.close(fig)
    return [fig1_path, fig2_path]


def _fmt_opt(val: float | None, fmt: str = ".3f") -> str:
    return "n/a" if val is None else format(val, fmt)


def render_results_markdown(results: dict[str, Any]) -> str:
    """Render deterministic Markdown summary tables from artifacts/results.json."""
    s_lex = results["summaries"]["lexical_baseline"]
    s_ch = results["summaries"]["cheap_run1"]
    s_st = results["summaries"]["strong_run1"]
    p_sc = results["paired_comparisons"]["strong_vs_cheap"]
    p_cl = results["paired_comparisons"]["cheap_vs_lexical"]
    p_sl = results["paired_comparisons"]["strong_vs_lexical"]
    dec = results["promotion_decision"]
    aa_ch = results["aa_reliability"]["cheap_judge"]
    aa_st = results["aa_reliability"]["strong_judge"]
    kc_ch = {p["n"]: p for p in results["kappa_subsampling_curve"]["cheap_judge"]}
    kc_st = {p["n"]: p for p in results["kappa_subsampling_curve"]["strong_judge"]}
    boot_ch = results["kappa_full_bootstrap_ci"]["cheap_judge"]
    boot_st = results["kappa_full_bootstrap_ci"]["strong_judge"]
    pwr = results["online_power_first_report"]["power"]

    def fmt_ci(ci: list[float] | None) -> str:
        return "n/a" if ci is None else f"[{ci[0] * 100:.1f}%, {ci[1] * 100:.1f}%]"

    def fmt_pct(v: float | None) -> str:
        return "n/a" if v is None else f"{v * 100:.1f}%"

    def fmt_cost(c: float | None) -> str:
        return "n/a" if c is None else f"${c * 1000.0:.3f}"

    def fmt_p(p: float) -> str:
        return "< 0.0001" if p < 0.0001 else f"{p:.4f}"

    lines = [
        f"### Main Benchmark Results (`N = {results['dataset']['test_n']}` source-disjoint RAGTruth test cases)",
        "",
        "| System | Valid JSON | ITT Accuracy (95% Wilson CI) | Complete-Case Acc | 3-Class ITT κ | Complete-Case κ | Cost / 1k ITT-correct |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| Lexical baseline (zero-LLM) | N/A | {s_lex['itt_accuracy_exact'] * 100:.1f}% {fmt_ci(s_lex['itt_accuracy_ci95_exact'])} | {fmt_pct(s_lex['complete_case_accuracy'])} | {_fmt_opt(s_lex['kappa_itt_exact'])} | {_fmt_opt(s_lex['kappa_complete_case'])} | $0.000 |",
        f"| `zai.glm-4.7-flash` (run 1) | {s_ch['valid_rate'] * 100:.1f}% | {s_ch['itt_accuracy_exact'] * 100:.1f}% {fmt_ci(s_ch['itt_accuracy_ci95_exact'])} | {fmt_pct(s_ch['complete_case_accuracy'])} | {_fmt_opt(s_ch['kappa_itt_exact'])} | {_fmt_opt(s_ch['kappa_complete_case'])} | {fmt_cost(s_ch['cost_per_itt_correct_usd_exact'])} |",
        f"| `claude-haiku-4-5` (run 1) | {s_st['valid_rate'] * 100:.1f}% | {s_st['itt_accuracy_exact'] * 100:.1f}% {fmt_ci(s_st['itt_accuracy_ci95_exact'])} | {fmt_pct(s_st['complete_case_accuracy'])} | {_fmt_opt(s_st['kappa_itt_exact'])} | {_fmt_opt(s_st['kappa_complete_case'])} | {fmt_cost(s_st['cost_per_itt_correct_usd_exact'])} |",
        "",
        "### Paired Comparisons (Exact Two-Sided McNemar & Newcombe Method 10 95% CI)",
        "",
        "| Comparison (B vs A) | b (only B) | c (only A) | Δ ITT (pp) | Newcombe 95% CI (pp) | Exact p-value |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Haiku 4.5 vs. GLM-4.7-flash (overall) | {p_sc['b_only_second_correct']} | {p_sc['c_only_first_correct']} | {p_sc['delta_pp']:+.2f} | [{p_sc['delta_ci95_pp'][0]:+.2f}, {p_sc['delta_ci95_pp'][1]:+.2f}] | {fmt_p(p_sc['p_value_exact_unrounded'])} |",
        f"| GLM-4.7-flash vs. Lexical (overall) | {p_cl['b_only_second_correct']} | {p_cl['c_only_first_correct']} | {p_cl['delta_pp']:+.2f} | [{p_cl['delta_ci95_pp'][0]:+.2f}, {p_cl['delta_ci95_pp'][1]:+.2f}] | {fmt_p(p_cl['p_value_exact_unrounded'])} |",
        f"| Haiku 4.5 vs. Lexical (overall) | {p_sl['b_only_second_correct']} | {p_sl['c_only_first_correct']} | {p_sl['delta_pp']:+.2f} | [{p_sl['delta_ci95_pp'][0]:+.2f}, {p_sl['delta_ci95_pp'][1]:+.2f}] | {fmt_p(p_sl['p_value_exact_unrounded'])} |",
    ]
    for tt, comps in sorted(results["paired_comparisons_by_task"].items()):
        for label, key in (
            (f"Haiku 4.5 vs. GLM ({tt}, n=150)", "strong_vs_cheap"),
            (f"GLM vs. Lexical ({tt}, n=150)", "cheap_vs_lexical"),
            (f"Haiku 4.5 vs. Lexical ({tt}, n=150)", "strong_vs_lexical"),
        ):
            pc = comps[key]
            lines.append(
                f"| {label} | {pc['b_only_second_correct']} | {pc['c_only_first_correct']} | {pc['delta_pp']:+.2f} | [{pc['delta_ci95_pp'][0]:+.2f}, {pc['delta_ci95_pp'][1]:+.2f}] | {fmt_p(pc['p_value_exact_unrounded'])} |"
            )

    lines.extend(
        [
            "",
            f"- **Pre-registered promotion decision (`{dec['rule']}`):** **`{dec['verdict']}`** (Δ = `{dec['delta_strong_minus_cheap_exact'] * 100:+.2f} pp` [exact `{dec['delta_strong_minus_cheap_exact']:.6f}`], exact `p = {dec['p_value_exact_unrounded']:.6f}`). Secondary per-task p-values above are unadjusted for multiple comparisons.",
            f"- **Cost ratio (Haiku 4.5 US regional profile / GLM-4.7-flash per ITT-correct verdict, from exact unrounded costs):** **{results['cost_ratio_strong_over_cheap'] if results['cost_ratio_strong_over_cheap'] is not None else 'n/a'}×**.",
            "",
            "### A/A Stochastic Diagnostics (`run1` vs. `run2` at `temperature = 0.0`)",
            "",
            f"- **GLM-4.7-flash:** flip rate **{aa_ch['prediction_flip_rate'] * 100:.2f}%** ({aa_ch['prediction_flip_count']}/{aa_ch['n']}, 95% Clopper-Pearson CI [{aa_ch['prediction_flip_rate_ci95'][0] * 100:.2f}%, {aa_ch['prediction_flip_rate_ci95'][1] * 100:.2f}%], one-sided 95% upper bound {aa_ch['prediction_flip_rate_upper95_onesided'] * 100:.2f}%), test-retest ITT κ = **{_fmt_opt(aa_ch['test_retest_kappa_itt'])}**, accuracy drift **{aa_ch['accuracy_drift_pp']:+.2f} pp** (exact drift p = {aa_ch['drift_p_value_exact']:.4f}).",
            f"- **Haiku 4.5:** flip rate **{aa_st['prediction_flip_rate'] * 100:.2f}%** ({aa_st['prediction_flip_count']}/{aa_st['n']}, 95% Clopper-Pearson CI [{aa_st['prediction_flip_rate_ci95'][0] * 100:.2f}%, {aa_st['prediction_flip_rate_ci95'][1] * 100:.2f}%], one-sided 95% upper bound {aa_st['prediction_flip_rate_upper95_onesided'] * 100:.2f}%), test-retest ITT κ = **{_fmt_opt(aa_st['test_retest_kappa_itt'])}**, accuracy drift **{aa_st['accuracy_drift_pp']:+.2f} pp** (exact drift p = {aa_st['drift_p_value_exact']:.4f}).",
            "",
            "### How Many Human Labels Before You Can Trust an LLM Judge? (Paired Stratified Subsampling Without Replacement)",
            "",
            "| Distinct human labels `n` | GLM-4.7-flash 95% subsampling interval (width) | Haiku 4.5 95% subsampling interval (width) | P(\\|κ_n − κ_full\\| ≥ 0.15) GLM | P(\\|κ_n − κ_full\\| ≥ 0.15) Haiku |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for n in sorted(kc_st.keys()):
        pc = kc_ch[n]
        ps = kc_st[n]
        lines.append(
            f"| {n} | [{_fmt_opt(pc['interval95_low'], '.2f')}, {_fmt_opt(pc['interval95_high'], '.2f')}] (**{_fmt_opt(pc['interval95_width'], '.2f')}**) | [{_fmt_opt(ps['interval95_low'], '.2f')}, {_fmt_opt(ps['interval95_high'], '.2f')}] (**{_fmt_opt(ps['interval95_width'], '.2f')}**) | {fmt_pct(pc['prob_abs_error_ge_015'])} | {fmt_pct(ps['prob_abs_error_ge_015'])} |"
        )
    anc = results["kappa_subsampling_curve"]["anchor_selection"]
    lines.extend(
        [
            "",
            f"- **Pre-fixed anchor-size criterion (`P(|κ_n − κ_full| ≥ 0.15) ≤ 5%`):** smallest evaluated grid sizes reaching the criterion are **`n = {anc['cheap_judge_min_n']}`** for GLM-4.7-flash and **`n = {anc['strong_judge_min_n']}`** for Haiku 4.5 (evaluated grid: `30, 60, 90, 150, 225, 300`; at `n = 450`, without-replacement error against `κ_full` is 0 by definition).",
            f"- **Superpopulation inference (`N = 450` stratified bootstrap 95% CI with replacement, assuming new i.i.d. draws from the same fixed task mix):** GLM-4.7-flash κ = **{_fmt_opt(s_ch['kappa_itt_exact'])}** ([{_fmt_opt(boot_ch['ci95_low'], '.3f')}, {_fmt_opt(boot_ch['ci95_high'], '.3f')}], width {_fmt_opt(boot_ch['ci95_width'], '.3f')}); Haiku 4.5 κ = **{_fmt_opt(s_st['kappa_itt_exact'])}** ([{_fmt_opt(boot_st['ci95_low'], '.3f')}, {_fmt_opt(boot_st['ci95_high'], '.3f')}], width {_fmt_opt(boot_st['ci95_width'], '.3f')}).",
            "",
            "### Online Experiment Sizing (`power`-first report, `blocks_release = false`)",
            "",
        ]
    )
    if pwr["status"] == "available":
        gain_note = (
            f" (detecting a **+5 pp gain** to {(pwr['baseline_rate'] + 0.05) * 100:.1f}% requires **{pwr['gain_required_n_per_arm']:,} traces/arm**, **{pwr['gain_required_n_total']:,} total**)"
            if pwr.get("gain_required_n_per_arm")
            else ""
        )
        lines.append(
            f"Detecting a **−5 pp drop** from Haiku 4.5's baseline ({pwr['baseline_rate'] * 100:.1f}% → {(pwr['baseline_rate'] - 0.05) * 100:.1f}%) at α = 0.05 and 80% power requires **{pwr['required_n_per_arm']:,} traces/arm** (**{pwr['required_n_total']:,} total**){gain_note}. Illustrative traffic tiers (updated post-preregistration for drop sizing): "
            + ", ".join(
                f"{k.replace('_traces_per_day', '')} traces/day → **{v} days**"
                for k, v in pwr["days_required_by_daily_traffic"].items()
            )
            + "."
        )
    else:
        lines.append(f"Online two-proportion sizing unavailable: {pwr['reason']}")
    return "\n".join(lines)


def sync_readme(repo_root: Path, results: dict[str, Any]) -> None:
    """Replace the generated results block in README.md from artifacts/results.json."""
    readme_path = repo_root / "README.md"
    if not readme_path.exists():
        return
    text = readme_path.read_text(encoding="utf-8")
    if README_START_MARKER not in text or README_END_MARKER not in text:
        raise ValueError("README.md is missing RESULTS:START / RESULTS:END markers.")
    block = f"{README_START_MARKER}\n{render_results_markdown(results)}\n{README_END_MARKER}"
    updated = re.sub(
        rf"{re.escape(README_START_MARKER)}.*?{re.escape(README_END_MARKER)}",
        lambda _: block,
        text,
        flags=re.DOTALL,
    )
    readme_path.write_text(updated, encoding="utf-8")


def verify_readme_sync(repo_root: Path) -> bool:
    """Fail if README.md numbers diverge from artifacts/results.json."""
    results_path = repo_root / "artifacts" / "results.json"
    readme_path = repo_root / "README.md"
    if not results_path.exists() or not readme_path.exists():
        raise FileNotFoundError("Both artifacts/results.json and README.md must exist.")
    results = json.loads(results_path.read_text(encoding="utf-8"))
    expected = f"{README_START_MARKER}\n{render_results_markdown(results)}\n{README_END_MARKER}"
    text = readme_path.read_text(encoding="utf-8")
    m = re.search(
        rf"{re.escape(README_START_MARKER)}.*?{re.escape(README_END_MARKER)}",
        text,
        flags=re.DOTALL,
    )
    if not m or m.group(0) != expected:
        raise AssertionError(
            "README.md results block diverges from artifacts/results.json. Run `make report`."
        )
    return True
