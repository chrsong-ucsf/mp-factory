#!/usr/bin/env python3
"""
fix_phase1_and_consensus_affines.py

Repairs legacy "liar affine" NIfTI headers in Phase 1 model predictions
(`mednext_predictions/`, `swin_unetr_predictions/`) and Phase 1 ensemble outputs
(`ensemble_out/`), squeezes 4D masks `(1, X, Y, Z)` to 3D `(X, Y, Z)`, and
injects TotalSegmentator small bowel (label 18 -> class 3) into consensus masks
where class 3 is absent.

Legacy Phase 1 predictions were saved in MONAI Orientationd("RAS") +
Spacingd((1.5, 1.5, 2.0)) voxel space while retaining the native un-resampled
CT affine in the NIfTI header. This script analytically reconstructs the exact
MONAI RAS (1.5, 1.5, 2.0) affine from the native CT or TotalSegmentator header
so physical-coordinate resampling in downstream autolabeling, Phase 2 training,
and JHU radiologist evaluation aligns accurately.
"""

import argparse
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional, Tuple

import nibabel as nib
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = REPO_ROOT / "code" / "evaluation"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from schema_mapping import resample_label_to_reference


TARGET_PIXDIM = np.array([1.5, 1.5, 2.0], dtype=np.float64)


def compute_monai_ras_affine_and_shape(
    native_affine: np.ndarray,
    native_shape: Tuple[int, int, int],
) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    """Derive exact MONAI Orientation('RAS') + Spacing((1.5, 1.5, 2.0)) affine and shape."""
    orig_ornt = nib.orientations.io_orientation(native_affine)
    targ_ornt = nib.orientations.axcodes2ornt(("R", "A", "S"))
    transform = nib.orientations.ornt_transform(orig_ornt, targ_ornt)

    aff_ras = native_affine @ nib.orientations.inv_ornt_aff(transform, native_shape)
    norms = np.linalg.norm(aff_ras[:3, :3], axis=0)
    aff_monai = aff_ras.copy()
    aff_monai[:3, :3] = aff_ras[:3, :3] / norms * TARGET_PIXDIM

    # Compute expected spatial shape following monai.data.utils.compute_shape_offset
    shape_ras = tuple(int(native_shape[int(transform[i, 0])]) for i in range(3))
    in_coords = [(0.0, float(dim) - 1.0) for dim in shape_ras]
    corners = np.asarray(np.meshgrid(*in_coords, indexing="ij")).reshape((3, -1))
    corners = np.concatenate(
        (corners, np.ones((1, corners.shape[1]), dtype=np.float64)), axis=0
    )
    corners_out = np.linalg.solve(aff_monai, aff_ras) @ corners
    norm_out = corners_out[:-1] / corners_out[-1]
    expected_shape = tuple(int(v) for v in np.round(np.ptp(norm_out, axis=1) + 1.0))

    return aff_monai, expected_shape


def to_3d(arr: np.ndarray) -> np.ndarray:
    """Convert 4D `(1, X, Y, Z)` or `(X, Y, Z, 1)` arrays to 3D without collapsing 3D singleton slices."""
    arr = np.asarray(arr)
    while arr.ndim > 3:
        if arr.shape[0] == 1:
            arr = arr[0]
        elif arr.shape[-1] == 1:
            arr = arr[..., 0]
        else:
            break
    return arr


def save_nifti_atomic(arr: np.ndarray, affine: np.ndarray, out_path: str, dtype) -> None:
    """Save a 3D NIfTI volume atomically with a clean header matching `affine`."""
    arr_3d = to_3d(arr)
    if arr_3d.ndim != 3:
        raise ValueError(f"Expected 3D array for {out_path}, got shape {arr_3d.shape}")

    tmp_path = f"{out_path}.tmp_{os.getpid()}.nii.gz"
    img = nib.Nifti1Image(arr_3d.astype(dtype, copy=False), affine)
    try:
        nib.save(img, tmp_path)
        os.replace(tmp_path, out_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def repair_volume_header(path: str, aff_monai: np.ndarray, dtype) -> bool:
    """Squeeze a 4D NIfTI volume to 3D and rewrite its header affine atomically."""
    if not os.path.isfile(path):
        return False
    nii = nib.load(path)
    arr = to_3d(np.asanyarray(nii.dataobj))
    save_nifti_atomic(arr, aff_monai, path, dtype)
    return True


def repair_subject(
    subject_id: str,
    data_dir: str,
    totalseg_dir: str,
    mednext_dir: str,
    swin_dir: str,
    ensemble_dir: str,
) -> dict:
    """Repair headers for one subject across Phase 1 predictions and consensus outputs."""
    res = {
        "subject_id": subject_id,
        "status": "OK",
        "sb_injected": False,
        "sb_voxels": 0,
        "shape_mismatch": False,
    }
    try:
        ct_path = os.path.join(data_dir, subject_id, "ct.nii.gz")
        ts_path = os.path.join(totalseg_dir, f"{subject_id}_gi_mask.nii.gz")
        ref_path: Optional[str] = (
            ct_path if os.path.isfile(ct_path) else (ts_path if os.path.isfile(ts_path) else None)
        )
        if ref_path is None:
            res["status"] = "SKIP_NO_REF"
            return res

        ref_nii = nib.load(ref_path)
        native_affine = ref_nii.affine
        native_shape = ref_nii.shape[:3]
        aff_monai, expected_shape = compute_monai_ras_affine_and_shape(native_affine, native_shape)

        cons_path = os.path.join(ensemble_dir, f"{subject_id}_consensus.nii.gz")
        cons_nii = nib.load(cons_path)
        cons_arr = to_3d(np.asanyarray(cons_nii.dataobj)).astype(np.uint8)

        if any(abs(a - b) > 1 for a, b in zip(cons_arr.shape, expected_shape)):
            res["status"] = f"SHAPE_MISMATCH:{cons_arr.shape}_vs_{expected_shape}"
            res["shape_mismatch"] = True
            return res

        # Inject TotalSegmentator small bowel (class 18 -> class 3) where consensus has no class 3
        if os.path.isfile(ts_path) and np.sum(cons_arr == 3) == 0:
            ts_nii = nib.load(ts_path)
            ts_arr = to_3d(np.asanyarray(ts_nii.dataobj))
            sb_mask = (ts_arr == 18).astype(np.uint8)
            if np.any(sb_mask):
                sb_res = resample_label_to_reference(
                    sb_mask, ts_nii.affine, aff_monai, cons_arr.shape, order=0, cval=0.0
                )
                inject_mask = (cons_arr == 0) & (sb_res > 0)
                n_inject = int(np.sum(inject_mask))
                if n_inject > 0:
                    cons_arr[inject_mask] = 3
                    res["sb_injected"] = True
                    res["sb_voxels"] = n_inject

        save_nifti_atomic(cons_arr, aff_monai, cons_path, np.uint8)
        repair_volume_header(
            os.path.join(ensemble_dir, f"{subject_id}_consensus_support.nii.gz"),
            aff_monai,
            np.uint8,
        )
        repair_volume_header(
            os.path.join(ensemble_dir, f"{subject_id}_uncertainty.nii.gz"),
            aff_monai,
            np.float32,
        )
        repair_volume_header(
            os.path.join(mednext_dir, f"{subject_id}_gi_seg.nii.gz"),
            aff_monai,
            np.uint8,
        )
        repair_volume_header(
            os.path.join(swin_dir, f"{subject_id}_gi_seg.nii.gz"),
            aff_monai,
            np.uint8,
        )
    except Exception as exc:
        res["status"] = f"ERROR:{exc}"

    return res


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Repair Phase 1 and ensemble NIfTI affines and inject TotalSeg small bowel."
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="/mnt/scratch/user/chrsong/mp-factory/CancerVerse_dbox",
    )
    parser.add_argument(
        "--totalseg_dir",
        type=str,
        default="/mnt/scratch/user/chrsong/mp-factory/results/totalseg_gi_masks_bdmap",
    )
    parser.add_argument(
        "--mednext_dir",
        type=str,
        default="/mnt/scratch/user/chrsong/mp-factory/results/mednext_predictions",
    )
    parser.add_argument(
        "--swin_dir",
        type=str,
        default="/mnt/scratch/user/chrsong/mp-factory/results/swin_unetr_predictions",
    )
    parser.add_argument(
        "--ensemble_dir",
        type=str,
        default="/mnt/scratch/user/chrsong/mp-factory/results/ensemble_out",
    )
    parser.add_argument("--num_workers", type=int, default=16)
    args = parser.parse_args()

    cons_files = sorted(glob.glob(os.path.join(args.ensemble_dir, "*_consensus.nii.gz")))
    subject_ids = [
        os.path.basename(p).replace("_consensus.nii.gz", "")
        for p in cons_files
        if ".tmp_" not in os.path.basename(p)
    ]
    print(f"[AffineFix] Found {len(subject_ids):,} consensus subjects in {args.ensemble_dir}", flush=True)

    ok = 0
    injected = 0
    mismatches = []
    errors = []

    with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
        futures = {
            executor.submit(
                repair_subject,
                sid,
                args.data_dir,
                args.totalseg_dir,
                args.mednext_dir,
                args.swin_dir,
                args.ensemble_dir,
            ): sid
            for sid in subject_ids
        }
        for idx, fut in enumerate(as_completed(futures), 1):
            r = fut.result()
            if r["status"] == "OK":
                ok += 1
                if r["sb_injected"]:
                    injected += 1
            elif r["shape_mismatch"]:
                mismatches.append((r["subject_id"], r["status"]))
            else:
                errors.append((r["subject_id"], r["status"]))

            if idx % 250 == 0 or idx == len(subject_ids):
                print(
                    f"[AffineFix] Progress {idx:,}/{len(subject_ids):,} | "
                    f"OK={ok:,} | SmallBowelInjected={injected:,} | "
                    f"ShapeMismatch={len(mismatches)} | Errors={len(errors)}",
                    flush=True,
                )

    if mismatches:
        print(f"ERROR: Detected {len(mismatches)} shape mismatches: {mismatches[:10]}", flush=True)
        sys.exit(1)
    if errors:
        print(f"ERROR: Detected {len(errors)} subject errors: {errors[:10]}", flush=True)
        sys.exit(1)

    print(f"[AffineFix] Completed cleanly: {ok:,} subjects repaired ({injected:,} with class-3 small bowel injected).", flush=True)


if __name__ == "__main__":
    main()
