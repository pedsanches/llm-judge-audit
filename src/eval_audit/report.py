"""Generate artifacts/results.json, publication figures, and verify README sync."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")

from eval_audit.stats import (
    aa_reliability,
    bootstrap_kappa_curve,
    exact_mcnemar,
    itt_summary,
    mcnemar_mde,
    mcnemar_power_n,
    power_first_report,
)

README_START_MARKER = "<!-- RESULTS:START -->"
README_END_MARKER = "<!-- RESULTS:END -->"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _itt_correct_flags(records: list[dict[str, Any]]) -> list[bool]:
    return [
        r["status"] == "valid" and r["pred"] is not None and bool(r["pred"]) == bool(r["gold"])
        for r in records
    ]


def _itt_preds(records: list[dict[str, Any]]) -> list[bool]:
    return [
        bool(r["pred"])
        if (r["status"] == "valid" and r["pred"] is not None)
        else (not bool(r["gold"]))
        for r in records
    ]


def build_results(repo_root: Path) -> dict[str, Any]:
    """Compute all metrics from frozen sanitized runs in artifacts/runs/ (100% offline)."""
    runs_dir = repo_root / "artifacts" / "runs"
    manifest = json.loads((repo_root / "manifests" / "dataset_manifest.json").read_text("utf-8"))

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

    loaded = {k: sorted(_load_jsonl(p), key=lambda r: r["id"]) for k, p in run_files.items()}
    ref_ids = [r["id"] for r in loaded["cheap_run1"]]
    for name, rows in loaded.items():
        if [r["id"] for r in rows] != ref_ids:
            raise ValueError(f"ID alignment mismatch in {name} vs cheap_run1.")

    gold = [bool(r["gold"]) for r in loaded["cheap_run1"]]
    strata = [str(r["task_type"]) for r in loaded["cheap_run1"]]
    n_test = len(ref_ids)

    cheap_model = loaded["cheap_run1"][0]["model"]
    strong_model = loaded["strong_run1"][0]["model"]

    summaries = {k: itt_summary(rows) for k, rows in loaded.items()}

    # Task-type breakdown for run1 of each judge + lexical baseline
    by_task: dict[str, dict[str, Any]] = {}
    for arm_name in ("lexical_baseline", "cheap_run1", "strong_run1"):
        arm_by_task: dict[str, Any] = {}
        for tt in sorted(set(strata)):
            sub = [r for r in loaded[arm_name] if r["task_type"] == tt]
            arm_by_task[tt] = itt_summary(sub)
        by_task[arm_name] = arm_by_task

    # Paired comparisons (ITT correctness)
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

    # A/A reliability for both judges
    aa_cheap = aa_reliability(
        [r["pred"] for r in loaded["cheap_run1"]],
        [r["pred"] for r in loaded["cheap_run2"]],
        _itt_correct_flags(loaded["cheap_run1"]),
        _itt_correct_flags(loaded["cheap_run2"]),
    )
    aa_strong = aa_reliability(
        [r["pred"] for r in loaded["strong_run1"]],
        [r["pred"] for r in loaded["strong_run2"]],
        _itt_correct_flags(loaded["strong_run1"]),
        _itt_correct_flags(loaded["strong_run2"]),
    )

    # Hero analysis: Cohen's kappa bootstrap CI width vs human-anchor size n
    sample_sizes = tuple(s for s in (30, 60, 100, 150, 300, n_test) if s <= n_test)
    kappa_curve_cheap = bootstrap_kappa_curve(
        gold, _itt_preds(loaded["cheap_run1"]), sample_sizes=sample_sizes, strata=strata
    )
    kappa_curve_strong = bootstrap_kappa_curve(
        gold, _itt_preds(loaded["strong_run1"]), sample_sizes=sample_sizes, strata=strata
    )

    # Cost ratio (strong / cheap per ITT-correct case)
    c_cheap = summaries["cheap_run1"]["cost_per_itt_correct_usd"]
    c_strong = summaries["strong_run1"]["cost_per_itt_correct_usd"]
    cost_ratio = round(c_strong / c_cheap, 2) if (c_cheap and c_strong) else None

    # Power-first online experiment sizing report
    online_power = power_first_report(
        baseline_rate=summaries["strong_run1"]["itt_accuracy"],
        target_delta=0.05,
        daily_traffic_scenarios=(5, 25, 100, 500),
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

    # Offline McNemar power sensitivity at N=n_test
    offline_power = {
        "n_test": n_test,
        "mde_at_pdisc_015_pp": round(mcnemar_mde(n_test, 0.15) * 100.0, 2),
        "mde_at_pdisc_020_pp": round(mcnemar_mde(n_test, 0.20) * 100.0, 2),
        "mde_at_observed_pdisc_pp": (
            round(mcnemar_mde(n_test, paired_strong_vs_cheap["discordant_rate"]) * 100.0, 2)
            if paired_strong_vs_cheap["discordant_rate"] > 0
            else None
        ),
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
            "test_hallucinated_rate": manifest["splits"]["test"]["hallucinated_rate"],
        },
        "models": {
            "cheap_judge": cheap_model,
            "strong_judge": strong_model,
        },
        "dev_lexical_tuning": dev_lexical,
        "summaries": summaries,
        "by_task": by_task,
        "paired_comparisons": {
            "strong_vs_cheap": paired_strong_vs_cheap,
            "cheap_vs_lexical": paired_cheap_vs_lexical,
            "strong_vs_lexical": paired_strong_vs_lexical,
        },
        "cost_ratio_strong_over_cheap": cost_ratio,
        "aa_reliability": {
            "cheap_judge": aa_cheap,
            "strong_judge": aa_strong,
        },
        "kappa_sample_size_curve": {
            "cheap_judge": kappa_curve_cheap,
            "strong_judge": kappa_curve_strong,
        },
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

    # Figure 1: Hero figure — Cohen's kappa 95% bootstrap CI width vs human-anchor size n
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=180)
    curves = [
        ("cheap_judge", "GLM-4.7-flash (cheap)", "#1f77b4", -2.5),
        ("strong_judge", "Claude Haiku 4.5 (strong)", "#d95f02", +2.5),
    ]
    for key, label, color, offset in curves:
        pts = results["kappa_sample_size_curve"][key]
        ns = [p["n"] + offset for p in pts]
        meds = [p["bootstrap_median"] for p in pts]
        lo = [p["bootstrap_median"] - p["ci95_low"] for p in pts]
        hi = [p["ci95_high"] - p["bootstrap_median"] for p in pts]
        widths = [p["ci95_width"] for p in pts]
        ax1.errorbar(
            ns, meds, yerr=[lo, hi], fmt="o-", capsize=4, color=color, linewidth=1.8, label=label
        )
        ax2.plot([p["n"] for p in pts], widths, "s-", color=color, linewidth=2.0, label=label)

    ax1.axhline(0.0, color="#666666", linestyle="--", linewidth=0.9, label="Chance (κ = 0)")
    ax1.set_title("Judge κ estimate & 95% bootstrap CI vs. human anchor size")
    ax1.set_xlabel("Human-labeled anchor size (n)")
    ax1.set_ylabel("Cohen's κ (ITT)")
    ax1.set_ylim(-0.1, 1.0)
    ax1.legend(frameon=False, fontsize=8.5, loc="lower right")

    ax2.axhline(0.20, color="#555555", linestyle=":", linewidth=1.1, label="CI width = 0.20")
    ax2.set_title("95% CI width shrinks with n (why n = 30 is too noisy)")
    ax2.set_xlabel("Human-labeled anchor size (n)")
    ax2.set_ylabel("95% CI width (κ units)")
    ax2.set_ylim(0.0, 0.85)
    ax2.legend(frameon=False, fontsize=8.5)

    fig.tight_layout()
    fig1_path = art_dir / "fig1_kappa_sample_size.png"
    fig.savefig(fig1_path, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Judge accuracy (ITT) by task type + Cost vs Accuracy summary
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=180)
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
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("ITT accuracy (%) with 95% Wilson CI")
    ax1.set_title("Hallucination-judge accuracy across RAGTruth task types")
    ax1.legend(frameon=False, fontsize=8.5, loc="lower right")

    # Right panel: Cost per 1,000 ITT-correct verdicts vs Overall ITT accuracy
    arm_points = [
        ("lexical_baseline", "Lexical\n($0)", "#888888"),
        ("cheap_run1", "GLM-4.7-flash", "#1f77b4"),
        ("strong_run1", "Claude Haiku 4.5", "#d95f02"),
    ]
    for arm_key, label, color in arm_points:
        s = results["summaries"][arm_key]
        cost_1k = (s["cost_per_itt_correct_usd"] or 0.0) * 1000.0
        acc = s["itt_accuracy"] * 100.0
        lo = (s["itt_accuracy"] - s["itt_accuracy_ci95"][0]) * 100.0
        hi = (s["itt_accuracy_ci95"][1] - s["itt_accuracy"]) * 100.0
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
            xytext=(8, -4),
            fontsize=8.5,
        )
    ax2.set_xlabel("Cost per 1,000 ITT-correct verdicts (USD)")
    ax2.set_ylabel("Overall ITT accuracy (%)")
    ax2.set_title("Quality vs. cost frontier (N = 450 source-disjoint cases)")
    ax2.set_ylim(45, 95)
    max_x = max(
        (results["summaries"][k]["cost_per_itt_correct_usd"] or 0.0) * 1000.0
        for k in ("cheap_run1", "strong_run1")
    )
    ax2.set_xlim(-0.15, max_x * 1.45)

    fig.tight_layout()
    fig2_path = art_dir / "fig2_judge_comparison.png"
    fig.savefig(fig2_path, bbox_inches="tight")
    plt.close(fig)
    return [fig1_path, fig2_path]


def render_results_markdown(results: dict[str, Any]) -> str:
    """Render deterministic Markdown summary tables from artifacts/results.json."""
    s_lex = results["summaries"]["lexical_baseline"]
    s_ch = results["summaries"]["cheap_run1"]
    s_st = results["summaries"]["strong_run1"]
    p_sc = results["paired_comparisons"]["strong_vs_cheap"]
    aa_ch = results["aa_reliability"]["cheap_judge"]
    aa_st = results["aa_reliability"]["strong_judge"]
    kc_ch = {p["n"]: p for p in results["kappa_sample_size_curve"]["cheap_judge"]}
    kc_st = {p["n"]: p for p in results["kappa_sample_size_curve"]["strong_judge"]}
    pwr = results["online_power_first_report"]["power"]

    def fmt_ci(ci: list[float]) -> str:
        return f"[{ci[0] * 100:.1f}%, {ci[1] * 100:.1f}%]"

    def fmt_cost(c: float | None) -> str:
        return "n/a" if c is None else f"${c * 1000.0:.3f}"

    lines = [
        "### Main Benchmark Results (`N = 450` source-disjoint RAGTruth test cases)",
        "",
        "| System | Valid JSON | ITT Accuracy (95% Wilson CI) | Complete-Case Acc | ITT κ | Cost / 1k ITT-correct |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Lexical baseline (zero-LLM) | {s_lex['valid_rate'] * 100:.1f}% | {s_lex['itt_accuracy'] * 100:.1f}% {fmt_ci(s_lex['itt_accuracy_ci95'])} | {s_lex['complete_case_accuracy'] * 100:.1f}% | {s_lex['kappa_itt']:.3f} | $0.000 |",
        f"| `zai.glm-4.7-flash` (run 1) | {s_ch['valid_rate'] * 100:.1f}% | {s_ch['itt_accuracy'] * 100:.1f}% {fmt_ci(s_ch['itt_accuracy_ci95'])} | {s_ch['complete_case_accuracy'] * 100:.1f}% | {s_ch['kappa_itt']:.3f} | {fmt_cost(s_ch['cost_per_itt_correct_usd'])} |",
        f"| `claude-haiku-4-5` (run 1) | {s_st['valid_rate'] * 100:.1f}% | {s_st['itt_accuracy'] * 100:.1f}% {fmt_ci(s_st['itt_accuracy_ci95'])} | {s_st['complete_case_accuracy'] * 100:.1f}% | {s_st['kappa_itt']:.3f} | {fmt_cost(s_st['cost_per_itt_correct_usd'])} |",
        "",
        "### Paired Comparison & A/A Noise Calibration",
        "",
        f"- **Haiku 4.5 vs. GLM-4.7-flash (paired ITT McNemar):** Δ = **{p_sc['delta_pp']:+.2f} pp** (95% CI [{p_sc['delta_ci95_pp'][0]:+.2f}, {p_sc['delta_ci95_pp'][1]:+.2f}] pp), discordant pairs `b = {p_sc['b_only_second_correct']}` / `c = {p_sc['c_only_first_correct']}`, exact two-sided **$p = {p_sc['p_value_exact']:.4f}$**.",
        f"- **Cost ratio (Haiku 4.5 / GLM-4.7-flash per ITT-correct verdict):** **{results['cost_ratio_strong_over_cheap']}×**.",
        f"- **GLM-4.7-flash A/A repeat (`run1` vs. `run2`):** prediction flip rate **{aa_ch['prediction_flip_rate'] * 100:.2f}%**, test-retest $\\kappa = {aa_ch['test_retest_kappa']:.3f}$, analytical 95% null bound on $|\\Delta|$ = **±{aa_ch['analytical_null_p95_delta_pp']:.2f} pp** (exact drift $p = {aa_ch['drift_p_value_exact']:.4f}$).",
        f"- **Haiku 4.5 A/A repeat (`run1` vs. `run2`):** prediction flip rate **{aa_st['prediction_flip_rate'] * 100:.2f}%**, test-retest $\\kappa = {aa_st['test_retest_kappa']:.3f}$, analytical 95% null bound on $|\\Delta|$ = **±{aa_st['analytical_null_p95_delta_pp']:.2f} pp** (exact drift $p = {aa_st['drift_p_value_exact']:.4f}$).",
        "",
        "### How Many Human Labels Before You Can Trust an LLM Judge? (Stratified Bootstrap κ)",
        "",
        "| Human anchor `n` | GLM-4.7-flash κ 95% CI (width) | Haiku 4.5 κ 95% CI (width) | P(\\|err\\| ≥ 0.15) Haiku |",
        "|---:|---:|---:|---:|",
    ]
    for n in sorted(kc_st.keys()):
        pc = kc_ch[n]
        ps = kc_st[n]
        lines.append(
            f"| {n} | [{pc['ci95_low']:.2f}, {pc['ci95_high']:.2f}] (**{pc['ci95_width']:.2f}**) | [{ps['ci95_low']:.2f}, {ps['ci95_high']:.2f}] (**{ps['ci95_width']:.2f}**) | {ps['prob_abs_error_ge_015'] * 100:.1f}% |"
        )
    lines.extend(
        [
            "",
            "### Online Experiment Sizing (`power`-first report, `blocks_release = false`)",
            "",
            f"Detecting a **5 pp** shift from Haiku 4.5's baseline ({pwr['baseline_rate'] * 100:.1f}%) at α = 0.05 and 80% power requires **{pwr['required_n_per_arm']:,} traces/arm** (**{pwr['required_n_total']:,} total**): "
            + ", ".join(
                f"{k.replace('_traces_per_day', '')} traces/day → **{v} days**"
                for k, v in pwr["days_required_by_daily_traffic"].items()
            )
            + ".",
        ]
    )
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
