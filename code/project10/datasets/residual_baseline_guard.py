from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

QUARANTINED_TOKENS = (
    "stage2",
    "stage_2",
    "phase3",
    "phase_3",
    "ensemble_out",
    "synthetictumors",
    "synthetic_tumors",
)

EXPECTED_SPLIT_COUNTS = {"train": 61, "val": 16, "test": 10}
GI_LABELS = {1: "stomach", 2: "duodenum", 3: "small_bowel", 4: "colon"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_not_quarantined(*paths: str | Path | None) -> None:
    for p in paths:
        if p is None:
            continue
        low = str(p).lower()
        for tok in QUARANTINED_TOKENS:
            if tok in low:
                raise ValueError(
                    f"Quarantined artifact reference blocked ({tok}): {p}"
                )


def load_and_verify_manifest(
    manifest_path: Path,
    expected_sha256: str | None = None,
    split: str = "train",
    allow_locked_test_eval: bool = False,
    split_col: str = "split",
    cluster_col: str = "cluster_id",
) -> tuple[list[dict[str, Any]], str]:
    """Load frozen 1D manifest, verify hash, enforce split lock & cluster disjointness."""
    assert_not_quarantined(manifest_path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Frozen manifest not found: {manifest_path}")

    contents = manifest_path.read_bytes()
    actual_sha = hashlib.sha256(contents).hexdigest()
    if expected_sha256 and actual_sha != expected_sha256.strip().lower():
        raise ValueError(
            f"Manifest SHA-256 mismatch: expected {expected_sha256}, got {actual_sha}"
        )

    if split == "test" and not allow_locked_test_eval:
        raise PermissionError(
            "Test split (n=10) is LOCKED during DEVELOPMENT_ONLY model selection. "
            "Pass --allow-locked-test-eval only for final frozen evaluation."
        )

    if manifest_path.suffix.lower() == ".json":
        manifest = json.loads(contents)
        if (manifest["status"] != "DEVELOPMENT_ONLY"
                or manifest["crop_mode"] != "foreground"
                or manifest.get("excluded_from_confirmatory_use") is not True):
            raise ValueError("Expected the frozen foreground development manifest")
        rows = manifest["cases"]
        for row in rows:
            if not row.get(cluster_col) or row.get("crop_mode") != "foreground":
                raise ValueError("Frozen case is missing its cluster or foreground crop setting")
    else:
        rows = list(csv.DictReader(contents.decode().splitlines(keepends=True)))

    def split_name(row: dict[str, Any]) -> str:
        value = row[split_col].strip().lower()
        return "val" if value == "validation" else value

    # Verify split counts and cluster disjointness across the full manifest
    counts: dict[str, int] = {}
    split_clusters: dict[str, set[str]] = {}
    for r in rows:
        sp = split_name(r)
        counts[sp] = counts.get(sp, 0) + 1
        if cluster_col in r and r[cluster_col]:
            split_clusters.setdefault(sp, set()).add(r[cluster_col].strip())

    for sp, expected_n in EXPECTED_SPLIT_COUNTS.items():
        if counts.get(sp, 0) != expected_n:
            raise ValueError(
                f"Manifest split count mismatch for '{sp}': "
                f"expected {expected_n}, got {counts.get(sp, 0)}"
            )

    splits = list(split_clusters.keys())
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            overlap = split_clusters[splits[i]] & split_clusters[splits[j]]
            if overlap:
                raise ValueError(
                    f"Cluster leakage detected between {splits[i]} and {splits[j]}: "
                    f"{len(overlap)} shared clusters"
                )

    selected = [r for r in rows if split_name(r) == split]
    return selected, actual_sha


def get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def stamp_dev_artifact(payload: dict[str, Any], manifest_sha256: str) -> dict[str, Any]:
    return {
        "cohort_status": "DEVELOPMENT_ONLY",
        "human_anatomical_signoff": "PENDING",
        "git_commit": get_git_commit(),
        "manifest_sha256": manifest_sha256,
        **payload,
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)