from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from skimage.metrics import structural_similarity as ssim

from code.project10.residual_baseline_guard import (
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


def run_identity_baseline(args: argparse.Namespace) -> None:
    rows, manifest_sha = load_and_verify_manifest(
        manifest_path=Path(args.manifest),
        expected_sha256=args.expected_sha256,
        split=args.split,
        allow_locked_test_eval=args.allow_locked_test_eval,
        split_col=args.split_col,
        cluster_col=args.cluster_col,
    )

    # TODO(codex): Instantiate MultiPhasePairedDataset from
    # code/project10/datasets/multiphase_paired_dataset.py using `rows`
    # with foreground-preserving crop enabled (128^3) and return raw HU arrays:
    # (ncct_hu, target_hu, gi_mask, support_mask).
    raise NotImplementedError(
        "Wire MultiPhasePairedDataset loader here to yield (ncct_hu, target_hu, gi_mask, support_mask)."
    )

    # After wiring `dataset`, uncomment below:
    # per_pair: list[dict[str, float]] = []
    # for sample in dataset:
    #     m = compute_pair_metrics(
    #         pred_hu=sample["ncct_hu"],  # Delta HU = 0 identity baseline
    #         target_hu=sample["target_hu"],
    #         ncct_hu=sample["ncct_hu"],
    #         gi_mask=sample.get("gi_mask"),
    #         support_mask=sample.get("support_mask"),
    #     )
    #     per_pair.append(m)
    #
    # summary = stamp_dev_artifact(
    #     {
    #         "experiment": "priority2_identity_baseline_delta0",
    #         "split": args.split,
    #         "n_pairs": len(per_pair),
    #         "aggregate_metrics": aggregate_metrics(per_pair),
    #     },
    #     manifest_sha256=manifest_sha,
    # )
    # write_json(Path(args.out_json), summary)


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