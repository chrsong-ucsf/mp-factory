from __future__ import annotations

import argparse
import csv
from tempfile import TemporaryDirectory
from pathlib import Path
from typing import Any

import numpy as np
from skimage.metrics import structural_similarity as ssim

from code.project10.datasets.residual_baseline_guard import (
    assert_not_quarantined,
    GI_LABELS,
    load_and_verify_manifest,
    stamp_dev_artifact,
    write_json,
)

HU_MIN, HU_MAX = -1000.0, 1000.0
HU_RANGE = HU_MAX - HU_MIN


def compute_pair_metrics(
    pred_hu: np.ndarray,
    target_hu: np.ndarray,
    ncct_hu: np.ndarray,
    gi_mask: np.ndarray | None = None,
    support_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute global and GI-organ-masked HU metrics on a 3D volume/crop."""
    pred = np.clip(pred_hu.astype(np.float32), HU_MIN, HU_MAX)
    tgt = np.clip(target_hu.astype(np.float32), HU_MIN, HU_MAX)
    ncct = np.clip(ncct_hu.astype(np.float32), HU_MIN, HU_MAX)

    valid = (
        support_mask.astype(bool)
        if support_mask is not None
        else np.ones_like(tgt, dtype=bool)
    )
    diff = pred[valid] - tgt[valid]
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff**2)))
    psnr = float(20.0 * np.log10(HU_RANGE / max(rmse, 1e-6)))

    # Pearson r on valid voxels
    p_flat = pred[valid] - pred[valid].mean()
    t_flat = tgt[valid] - tgt[valid].mean()
    denom = float(np.linalg.norm(p_flat) * np.linalg.norm(t_flat))
    pearson_r = float(np.dot(p_flat, t_flat) / denom) if denom > 1e-8 else 0.0

    # 3D SSIM (slice-averaged axial SSIM if volume is large or non-cubic)
    ssim_val = float(ssim(tgt, pred, data_range=HU_RANGE))

    # Residual (Delta HU) magnitude diagnostics
    delta_pred = pred[valid] - ncct[valid]
    delta_tgt = tgt[valid] - ncct[valid]
    out: dict[str, float] = {
        "global_mae_hu": mae,
        "global_rmse_hu": rmse,
        "global_psnr_db": psnr,
        "global_ssim": ssim_val,
        "global_pearson_r": pearson_r,
        "delta_target_abs_mean_hu": float(np.mean(np.abs(delta_tgt))),
        "delta_pred_abs_mean_hu": float(np.mean(np.abs(delta_pred))),
    }

    if gi_mask is not None:
        gi_any = (gi_mask > 0) & valid
        if np.any(gi_any):
            out["gi_all_mae_hu"] = float(np.mean(np.abs(pred[gi_any] - tgt[gi_any])))
            out["gi_all_voxels"] = float(np.sum(gi_any))
        for lbl, name in GI_LABELS.items():
            m = (gi_mask == lbl) & valid
            if np.any(m):
                out[f"gi_{name}_mae_hu"] = float(np.mean(np.abs(pred[m] - tgt[m])))
                out[f"gi_{name}_voxels"] = float(np.sum(m))

    return out


def aggregate_metrics(per_pair: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    keys = sorted({k for row in per_pair for k in row})
    agg: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = [row[k] for row in per_pair if k in row and np.isfinite(row[k])]
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            agg[k] = {
                "n": int(len(vals)),
                "mean": float(arr.mean()),
                "std": float(arr.std()),
                "median": float(np.median(arr)),
            }
    return agg


def build_foreground_dataset(cases: list[dict[str, Any]]):
    """Project the selected frozen cases into the paired dataset's CSV interface."""
    from code.project10.datasets.multiphase_paired_dataset import MultiphasePairedDataset
    from code.project10.training.build_audited_manifest import input_paths

    mask_dirs = {Path(case["paths"]["mask"]).resolve().parent for case in cases}
    if len(mask_dirs) != 1:
        raise ValueError("Expected one frozen TotalSegmentator mask directory")
    mask_dir = mask_dirs.pop()
    registration_rows = []
    for case in cases:
        row = case["row"]
        expected_paths = {name: str(Path(path).resolve()) for name, path in case["paths"].items()}
        assert_not_quarantined(*expected_paths.values())
        if input_paths(row, mask_dir) != expected_paths:
            raise ValueError("Paired dataset path resolution differs from the frozen manifest")
        registration_rows.append(row)

    with TemporaryDirectory(prefix="p2-paired-") as tmp:
        manifest = Path(tmp) / "pairs.csv"
        with manifest.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(registration_rows[0]))
            writer.writeheader()
            writer.writerows(registration_rows)
        dataset = MultiphasePairedDataset(
            registration_csv=str(manifest),
            base_dir=str(Path.cwd()),
            mask_dir=str(mask_dir),
            target_shape=(128, 128, 128),
            totalseg_task="total",
            crop_mode="foreground",
        )
    if dataset.df["pair_id"].tolist() != [row["pair_id"] for row in registration_rows]:
        raise ValueError("Paired dataset changed the frozen split membership")
    return dataset


# The paired loader maps [-1000, 2000] HU to [-0.5, 1] without an offset.
PAIRED_HU_SCALE = 2000.0


def run_identity_baseline(args: argparse.Namespace) -> None:
    rows, manifest_sha = load_and_verify_manifest(
        manifest_path=Path(args.manifest),
        expected_sha256=args.expected_sha256,
        split=args.split,
        allow_locked_test_eval=args.allow_locked_test_eval,
        split_col=args.split_col,
        cluster_col=args.cluster_col,
    )

    dataset = build_foreground_dataset(rows)
    per_pair = []
    for sample in dataset:
        ncct_hu = sample["ncct"][0].numpy() * PAIRED_HU_SCALE
        per_pair.append(compute_pair_metrics(
            pred_hu=ncct_hu,
            target_hu=sample["target"][0].numpy() * PAIRED_HU_SCALE,
            ncct_hu=ncct_hu,
            gi_mask=sample["mask"][0].numpy(),
            support_mask=sample["target_support"][0].numpy(),
        ))
    summary = stamp_dev_artifact(
        {
            "experiment": "priority2_identity_baseline_delta0",
            "split": args.split,
            "crop_mode": "foreground",
            "n_pairs": len(per_pair),
            "aggregate_metrics": aggregate_metrics(per_pair),
        },
        manifest_sha256=manifest_sha,
    )
    assert_not_quarantined(args.out_json)
    write_json(Path(args.out_json), summary)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Priority 2 Identity Baseline (Delta HU = 0)")
    p.add_argument("--manifest", required=True, type=str)
    p.add_argument("--expected-sha256", default=None, type=str)
    p.add_argument("--split", default="val", choices=["train", "val", "test"])
    p.add_argument("--allow-locked-test-eval", action="store_true")
    p.add_argument("--split-col", default="split", type=str)
    p.add_argument("--cluster-col", default="cluster_id", type=str)
    p.add_argument("--out-json", required=True, type=str)
    return p.parse_args()


if __name__ == "__main__":
    run_identity_baseline(parse_args())
