"""Download, verify, and freeze source-disjoint dev/test splits from ParticleMedia/RAGTruth.

Raw texts are never committed to this repository (RAGTruth derives from CNN/DM, MS MARCO,
and Yelp). Instead, this module pins the upstream commit SHA, verifies raw SHA-256 hashes,
and stores record IDs, text-free metadata hashes, and split hashes in
``manifests/dataset_manifest.json``.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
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
_WS_RE = re.compile(r"\s+")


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


def sha256_case_metadata(rows: list[dict[str, Any]]) -> str:
    """Deterministic text-free hash of case IDs, source IDs, task types, generators, and gold."""
    h = hashlib.sha256()
    for row in sorted(rows, key=lambda r: str(r["id"])):
        meta = {
            "id": str(row["id"]),
            "source_id": str(row["source_id"]),
            "task_type": str(row["task_type"]),
            "generator_model": str(row["generator_model"]),
            "gold": bool(row["gold"] if "gold" in row else row["hallucinated"]),
        }
        line = json.dumps(meta, sort_keys=True, ensure_ascii=False) + "\n"
        h.update(line.encode("utf-8"))
    return h.hexdigest()


def _norm_text(text: str) -> str:
    return _WS_RE.sub(" ", text).strip().lower()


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
        chosen = min(candidates, key=lambda r: (model_counts[r["model"]], str(r["id"])))
        model_counts[chosen["model"]] += 1
        selected.append(chosen)
    return selected


def _validate_split_invariants(
    dev_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    raw_responses_by_id: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Enforce source-disjointness, cardinality, split hygiene, and quality invariants."""
    for name, expected_upstream, rows in (
        ("dev", "train", dev_rows),
        ("test", "test", test_rows),
    ):
        if not rows:
            raise ValueError(f"Split '{name}' is empty.")
        ids = [str(r["id"]) for r in rows]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate response id in '{name}' split.")
        sids = [str(r["source_id"]) for r in rows]
        if len(set(sids)) != len(sids):
            raise ValueError(f"Duplicate source_id in '{name}' split (clustering violation).")
        for r in rows:
            if r["task_type"] not in TASK_TYPES:
                raise ValueError(f"Unexpected task_type {r['task_type']!r} in '{name}' split.")
            if r["upstream_split"] != expected_upstream:
                raise ValueError(
                    f"Split leakage: row {r['id']} in '{name}' came from upstream "
                    f"split {r['upstream_split']!r} (expected {expected_upstream!r})."
                )
            if raw_responses_by_id is not None:
                raw_r = raw_responses_by_id.get(str(r["id"]))
                if raw_r is None or raw_r.get("quality") != "good":
                    raise ValueError(
                        f"Row {r['id']} in '{name}' failed quality == 'good' invariant."
                    )

    dev_sids = {str(r["source_id"]) for r in dev_rows}
    test_sids = {str(r["source_id"]) for r in test_rows}
    if not dev_sids.isdisjoint(test_sids):
        raise ValueError("Source ID leakage detected between dev and test splits.")

    dev_ctx = {_norm_text(r["source_context"]) for r in dev_rows}
    test_ctx = {_norm_text(r["source_context"]) for r in test_rows}
    if not dev_ctx.isdisjoint(test_ctx):
        raise ValueError("Normalized source_context overlap detected between dev and test splits.")


def _summarize_split(rows: list[dict[str, Any]]) -> dict[str, Any]:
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
        "hallucinated_rate": round(sum(int(r["hallucinated"]) for r in rows) / len(rows), 4),
        "by_task": dict(sorted(by_task.items())),
        "by_generator_model": dict(sorted(by_gen.items())),
        "sha256": sha256_jsonl_rows(rows),
        "case_metadata_sha256": sha256_case_metadata(rows),
        "ids": [r["id"] for r in rows],
    }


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
        _validate_split_invariants(dev_rows, test_rows, raw_responses_by_id=responses_by_id)

        manifest_updated = False
        for name, rows in (("dev", dev_rows), ("test", test_rows)):
            spec = manifest["splits"][name]
            recomputed = _summarize_split(rows)
            if recomputed["sha256"] != spec["sha256"]:
                raise ValueError(
                    f"Frozen {name} split hash mismatch: expected {spec['sha256']}, "
                    f"got {recomputed['sha256']}"
                )
            for key in (
                "n",
                "unique_sources",
                "hallucinated_count",
                "by_task",
                "by_generator_model",
                "ids",
            ):
                if recomputed[key] != spec[key]:
                    raise ValueError(f"Frozen {name} split metadata mismatch on '{key}'.")
            if "case_metadata_sha256" not in spec:
                spec["case_metadata_sha256"] = recomputed["case_metadata_sha256"]
                manifest_updated = True
            elif spec["case_metadata_sha256"] != recomputed["case_metadata_sha256"]:
                raise ValueError(f"Frozen {name} split case_metadata_sha256 mismatch.")
        if manifest_updated:
            manifest_path.write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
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
        _validate_split_invariants(dev_rows, test_rows, raw_responses_by_id=responses_by_id)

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
                    "McNemar and subsampling analyses valid by design."
                ),
            },
            "splits": {
                "dev": _summarize_split(dev_rows),
                "test": _summarize_split(test_rows),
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


def load_manifest(repo_root: Path) -> dict[str, Any]:
    manifest_path = repo_root / "manifests" / "dataset_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def load_frozen_split(repo_root: Path, split: str) -> list[dict[str, Any]]:
    """Load a frozen split and verify its exact IDs, cardinality, and SHA-256 against manifest."""
    if split not in ("dev", "test"):
        raise ValueError(f"Unsupported split {split!r}; expected 'dev' or 'test'.")
    manifest = load_manifest(repo_root)
    spec = manifest["splits"][split]

    path = repo_root / "data" / "frozen" / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Frozen split not found: {path}. Run `make data` first.")
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    if len(rows) != spec["n"]:
        raise ValueError(
            f"Frozen split '{split}' row count mismatch: expected {spec['n']}, got {len(rows)}."
        )
    ids = [str(r["id"]) for r in rows]
    if ids != spec["ids"]:
        raise ValueError(
            f"Frozen split '{split}' IDs do not match manifests/dataset_manifest.json."
        )
    actual_hash = sha256_jsonl_rows(rows)
    if actual_hash != spec["sha256"]:
        raise ValueError(
            f"Frozen split '{split}' SHA-256 mismatch: expected {spec['sha256']}, got {actual_hash}."
        )
    if "case_metadata_sha256" in spec:
        meta_hash = sha256_case_metadata(rows)
        if meta_hash != spec["case_metadata_sha256"]:
            raise ValueError(
                f"Frozen split '{split}' case_metadata_sha256 mismatch: "
                f"expected {spec['case_metadata_sha256']}, got {meta_hash}."
            )
    return rows
