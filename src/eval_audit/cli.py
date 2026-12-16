"""Command-line interface for llm-judge-audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval_audit.baseline import (
    FROZEN_DEV_THRESHOLDS,
    evaluate_lexical_baseline,
    tune_lexical_threshold,
)
from eval_audit.data import build_frozen_splits, load_frozen_split
from eval_audit.extract import extract_eval_log
from eval_audit.report import build_results, generate_figures, sync_readme, verify_readme_sync


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="eval-audit")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("prepare-data", help="Download RAGTruth and freeze dev/test splits")
    sub.add_parser("baseline", help="Verify dev lexical thresholds and evaluate frozen on test")

    p_ext = sub.add_parser("extract", help="Extract sanitized JSONL from an inspect-ai .eval log")
    p_ext.add_argument("--log", required=True, type=Path)
    p_ext.add_argument("--out", required=True, type=Path)
    p_ext.add_argument("--split", default="test")
    p_ext.add_argument("--allow-partial", action="store_true")

    sub.add_parser("report", help="Recompute results.json, figures, and sync README offline")
    sub.add_parser("verify-readme", help="Verify README.md matches artifacts/results.json")

    args = parser.parse_args(argv)
    root = _repo_root()

    if args.cmd == "prepare-data":
        manifest = build_frozen_splits(root)
        print(
            f"Prepared frozen RAGTruth splits: dev={manifest['splits']['dev']['n']} "
            f"(sha256={manifest['splits']['dev']['sha256'][:12]}), "
            f"test={manifest['splits']['test']['n']} "
            f"(sha256={manifest['splits']['test']['sha256'][:12]})"
        )
        return 0

    if args.cmd == "baseline":
        dev_rows = load_frozen_split(root, "dev")
        test_rows = load_frozen_split(root, "test")
        tuning = tune_lexical_threshold(dev_rows)
        recomputed_map = {tt: info["threshold"] for tt, info in tuning["by_task"].items()}
        if recomputed_map != FROZEN_DEV_THRESHOLDS:
            raise ValueError(
                f"Dev tuning diverged from frozen thresholds: got {recomputed_map}, "
                f"expected {FROZEN_DEV_THRESHOLDS}."
            )
        summary, records = evaluate_lexical_baseline(test_rows, FROZEN_DEV_THRESHOLDS)
        runs_dir = root / "artifacts" / "runs"
        runs_dir.mkdir(parents=True, exist_ok=True)
        (runs_dir / "dev_lexical_tuning.json").write_text(
            json.dumps(tuning, indent=2) + "\n", encoding="utf-8"
        )
        with (runs_dir / "test_lexical_baseline.jsonl").open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, sort_keys=True) + "\n")
        print(
            f"Lexical baseline verified on dev ({FROZEN_DEV_THRESHOLDS}); "
            f"test ITT acc={summary['itt_accuracy']}, kappa={summary['kappa_itt']}"
        )
        return 0

    if args.cmd == "extract":
        info = extract_eval_log(
            args.log,
            args.out,
            repo_root=root,
            expected_split=args.split,
            require_full_split=not args.allow_partial,
        )
        print(json.dumps(info, indent=2))
        return 0

    if args.cmd == "report":
        results = build_results(root)
        figs = generate_figures(root, results)
        if (root / "README.md").exists():
            sync_readme(root, results)
        print(f"Wrote artifacts/results.json and {len(figs)} figures.")
        return 0

    if args.cmd == "verify-readme":
        verify_readme_sync(root)
        print("OK: README.md matches artifacts/results.json.")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
