"""Download, verify, and freeze source-disjoint dev/test splits from ParticleMedia/RAGTruth.

Raw texts are never committed to this repository (RAGTruth derives from CNN/DM, MS MARCO,
and Yelp). Instead, this module pins the upstream commit SHA, verifies raw SHA-256 hashes,
and stores only record IDs and split hashes in ``manifests/dataset_manifest.json``.
"""

from __future__ import annotations

import hashlib
import json
import random
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

RAGTRUTH_COMMIT = "c103204b9ce28d6bbad859304bf30de72b8ed8fe"
RAGTRUTH_RAW_BASE = (
    f"https://raw.githubusercontent.com/ParticleMedia/RAGTruth/{RAGTRUTH_COMMIT}/dataset"
)
EXPECTED_RAW_SHA256 = {
    "source_info.jsonl": "0dffc26ea9f3c1c3d7c7e8336b56ef1646e3cec876edffcca3c9c624d12d578b",
    "response.jsonl": "e4c2e4ac24fff676d8984cc61c35d791612fadc58015335d97dd632375e18073",
}

TASK_TYPES = ("Data2txt", "QA", "Summary")
DEFAULT_SEED = 20261216
DEV_PER_TASK = 30  # 90 total dev cases (30 per task type), drawn strictly from train


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_jsonl_rows(rows: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for row in rows:
        line = json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n"
        h.update(line.encode("utf-8"))
    return h.hexdigest()


def download_raw_ragtruth(raw_dir: Path) -> dict[str, str]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for fname, expected in EXPECTED_RAW_SHA256.items():
        dst = raw_dir / fname
        if not dst.exists():
            url = f"{RAGTRUTH_RAW_BASE}/{fname}"
            urllib.request.urlretrieve(url, dst)
        actual = sha256_file(dst)
        if actual != expected:
            raise ValueError(
                f"SHA-256 mismatch for {fname}: expected {expected}, got {actual}. "
                "Delete data/raw and re-run make data."
            )
        hashes[fname] = actual
    return hashes


def format_source_context(source_row: dict[str, Any]) -> str:
    """Render RAGTruth source_info into a clean, uniform text representation."""
    task_type = source_row["task_type"]
    info = source_row["source_info"]
    if task_type == "Summary":
        return str(info).strip()
    if task_type == "QA":
        question = info.get("question", "").strip()
        passages = info.get("passages", "").strip()
        return f"Question: {question}\n\nReference Passages:\n{passages}"
    if task_type == "Data2txt":
        return json.dumps(info, ensure_ascii=False, indent=2, sort_keys=True)
    return str(info)


def _select_one_per_source(
    by_source: dict[str, list[dict[str, Any]]],
    rng: random.Random,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Select strictly 1 response per unique source_id, balancing generator models."""
    source_ids = sorted(by_source.keys())
    rng.shuffle(source_ids)
    if limit is not None:
        source_ids = source_ids[:limit]

    model_counts: dict[str, int] = defaultdict(int)
    selected: list[dict[str, Any]] = []
    for sid in sorted(source_ids):
        candidates = sorted(by_source[sid], key=lambda r: (r["model"], str(r["id"])))
        rng.shuffle(candidates)
        # Pick the candidate whose generator model has been selected least so far
        chosen = min(candidates, key=lambda r: (model_counts[r["model"]], str(r["id"])))
        model_counts[chosen["model"]] += 1
        selected.append(chosen)
    return selected


def build_frozen_splits(
    repo_root: Path,
    seed: int = DEFAULT_SEED,
    dev_per_task: int = DEV_PER_TASK,
) -> dict[str, Any]:
    """Build or verify frozen source-disjoint dev (90) and test (450) splits."""
    raw_dir = repo_root / "data" / "raw"
    frozen_dir = repo_root / "data" / "frozen"
    manifest_path = repo_root / "manifests" / "dataset_manifest.json"
    frozen_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    raw_hashes = download_raw_ragtruth(raw_dir)

    sources: dict[str, dict[str, Any]] = {}
    with (raw_dir / "source_info.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            sources[str(row["source_id"])] = row

    responses_by_id: dict[str, dict[str, Any]] = {}
    train_by_task_source: dict[str, dict[str, list[dict[str, Any]]]] = {
        t: defaultdict(list) for t in TASK_TYPES
    }
    test_by_task_source: dict[str, dict[str, list[dict[str, Any]]]] = {
        t: defaultdict(list) for t in TASK_TYPES
    }

    with (raw_dir / "response.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            rid = str(row["id"])
            sid = str(row["source_id"])
            responses_by_id[rid] = row
            if row.get("quality") != "good":
                continue
            src = sources[sid]
            tt = src["task_type"]
            if tt not in TASK_TYPES:
                continue
            if row["split"] == "train":
                train_by_task_source[tt][sid].append(row)
            elif row["split"] == "test":
                test_by_task_source[tt][sid].append(row)

    def materialize(r: dict[str, Any]) -> dict[str, Any]:
        sid = str(r["source_id"])
        src = sources[sid]
        labels = r.get("labels", [])
        return {
            "id": str(r["id"]),
            "source_id": sid,
            "task_type": src["task_type"],
            "source_dataset": src.get("source", ""),
            "generator_model": r["model"],
            "upstream_split": r["split"],
            "hallucinated": len(labels) > 0,
            "num_hallucination_spans": len(labels),
            "source_context": format_source_context(src),
            "response_text": r["response"],
        }

    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        dev_rows = [materialize(responses_by_id[rid]) for rid in manifest["splits"]["dev"]["ids"]]
        test_rows = [materialize(responses_by_id[rid]) for rid in manifest["splits"]["test"]["ids"]]
        for name, rows in (("dev", dev_rows), ("test", test_rows)):
            actual_hash = sha256_jsonl_rows(rows)
            expected_hash = manifest["splits"][name]["sha256"]
            if actual_hash != expected_hash:
                raise ValueError(
                    f"Frozen {name} split hash mismatch: expected {expected_hash}, got {actual_hash}"
                )
    else:
        rng = random.Random(seed)
        dev_raw: list[dict[str, Any]] = []
        test_raw: list[dict[str, Any]] = []
        for tt in TASK_TYPES:
            dev_raw.extend(
                _select_one_per_source(train_by_task_source[tt], rng, limit=dev_per_task)
            )
            test_raw.extend(_select_one_per_source(test_by_task_source[tt], rng, limit=None))

        dev_rows = [materialize(r) for r in sorted(dev_raw, key=lambda x: str(x["id"]))]
        test_rows = [materialize(r) for r in sorted(test_raw, key=lambda x: str(x["id"]))]

        # Hard invariants: zero source overlap, strictly 1 response per source_id
        dev_sids = {r["source_id"] for r in dev_rows}
        test_sids = {r["source_id"] for r in test_rows}
        assert len(dev_sids) == len(dev_rows), "Duplicate source_id in dev split"
        assert len(test_sids) == len(test_rows), "Duplicate source_id in test split"
        assert dev_sids.isdisjoint(test_sids), "Source leakage between dev and test splits"

        def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
            by_task: dict[str, dict[str, int]] = {}
            by_gen: dict[str, int] = defaultdict(int)
            for row in rows:
                tt = row["task_type"]
                by_task.setdefault(tt, {"total": 0, "hallucinated": 0})
                by_task[tt]["total"] += 1
                by_task[tt]["hallucinated"] += int(row["hallucinated"])
                by_gen[row["generator_model"]] += 1
            return {
                "n": len(rows),
                "unique_sources": len({r["source_id"] for r in rows}),
                "hallucinated_count": sum(int(r["hallucinated"]) for r in rows),
                "hallucinated_rate": round(
                    sum(int(r["hallucinated"]) for r in rows) / len(rows), 4
                ),
                "by_task": by_task,
                "by_generator_model": dict(sorted(by_gen.items())),
                "sha256": sha256_jsonl_rows(rows),
                "ids": [r["id"] for r in rows],
            }

        manifest = {
            "upstream": {
                "repo": "https://github.com/ParticleMedia/RAGTruth",
                "commit": RAGTRUTH_COMMIT,
                "license": "MIT (derived texts from CNN/DM, MS MARCO, Yelp are not redistributed)",
                "raw_sha256": raw_hashes,
            },
            "sampling_policy": {
                "seed": seed,
                "quality_filter": "good",
                "responses_per_source_id": 1,
                "rationale": (
                    "RAGTruth has 6 model responses per source_id. Sampling strictly 1 response "
                    "per unique source_id eliminates document-level clustering and makes paired "
                    "McNemar and i.i.d. bootstrap intervals valid by design."
                ),
            },
            "splits": {
                "dev": summarize(dev_rows),
                "test": summarize(test_rows),
            },
        }
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    for name, rows in (("dev", dev_rows), ("test", test_rows)):
        out = frozen_dir / f"{name}.jsonl"
        with out.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    return manifest


def load_frozen_split(repo_root: Path, split: str) -> list[dict[str, Any]]:
    path = repo_root / "data" / "frozen" / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Frozen split not found: {path}. Run `make data` first.")
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]
