"""
evaluate_jhu_radiologist_gpu.py

GPU-Accelerated Evaluation & Audit Pipeline against Expert Radiologist Annotations.

Evaluates multi-organ 3D segmentation predictions (MedNeXt, Swin-UNETR, TotalSegmentator,
and Multi-Model Consensus) against expert radiologist-corrected ground truth masks
from the JHU BDMAP dataset.

Features:
  - Full PyTorch CUDA Acceleration for 3D tensor metrics (Dice, IoU, Precision, Sensitivity, Specificity).
  - 3D Morphological Erosion & Fast Distance Transform for HD95.
  - Topological Betti-0 (connected components count difference |Δβ0|).
  - Multi-phase annotation propagation rules from radiologist_clinical_feedback.md.
  - Multi-model evaluation reporting in a consolidated CSV.

Usage:
  python evaluate_jhu_radiologist_gpu.py \
    --jhu_dir /mnt/scratch/user/chrsong/mp-factory/JHU_data_radiologist_corrected \
    --pred_dirs \
      /mnt/scratch/user/chrsong/mp-factory/results/mednext_predictions \
      /mnt/scratch/user/chrsong/mp-factory/results/swin_unetr_predictions \
      /mnt/scratch/user/chrsong/mp-factory/results/totalseg_gi_masks_bdmap \
      /mnt/scratch/user/chrsong/mp-factory/results/ensemble_out \
    --model_names MedNeXt Swin-UNETR TotalSegmentator EnsembleConsensus \
    --out_csv /mnt/scratch/user/chrsong/mp-factory/results/jhu_radiologist_gpu_audit_summary.csv
"""

import os
import sys
import glob
import argparse
import gc
import numpy as np
import pandas as pd
import nrrd
import nibabel as nib
import torch
import SimpleITK as sitk
from scipy.ndimage import label, binary_erosion, distance_transform_edt

# GT BDMAP Label Definition (radiologist NRRD ground truth)
# Derived from embedded NRRD segment definitions:
#   1=esophagus, 2=stomach, 3=duodenum, 4=intestine (small bowel), 5=colon, 6=rectum
# Models evaluate the four primary GI targets:
GT_ORGAN_MAP = {
    2: 'stomach',
    3: 'duodenum',
    4: 'small_bowel',  # 'intestine' in NRRD
    5: 'colon'         # 'colon' & 'rectum' in NRRD (unified large bowel)
}
# Note: GT label 1 = esophagus — excluded since GI models were not trained on esophagus.
# Rectum (label 6) is unified into colon (label 5) following standard abdominopelvic guidelines.

# JHU Patient Clustering Map (5 distinct patients across the 11 multi-phase scans)
JHU_SCAN_TO_PATIENT_MAP = {
    "BDMAP_00242113": "PATIENT_1",
    "BDMAP_00242114": "PATIENT_1",
    "BDMAP_00242115": "PATIENT_1",
    "BDMAP_00242116": "PATIENT_1",
    "BDMAP_00242131": "PATIENT_2",
    "BDMAP_00242132": "PATIENT_2",
    "BDMAP_00242133": "PATIENT_2",
    "BDMAP_00242134": "PATIENT_3",
    "BDMAP_00242135": "PATIENT_4",
    "BDMAP_00242136": "PATIENT_4",
    "BDMAP_00394224": "PATIENT_5",
}

# Per-model label remapping: maps prediction label IDs -> GT label IDs
# GI Models (MedNeXt, Swin-UNETR, Ensemble): 1=stomach, 2=duodenum, 3=small_bowel, 4=colon
# TotalSegmentator v2 full-body labels: 6=stomach, 19=duodenum, 18=small_bowel, 20=colon
MODEL_LABEL_REMAP = {
    'MedNeXt':             {1: 2, 2: 3, 3: 4, 4: 5},
    'MedNeXt_Phase2':      {1: 2, 2: 3, 3: 4, 4: 5},
    'MedNeXt_Phase3':      {1: 2, 2: 3, 3: 4, 4: 5},
    'MedNeXt_Pool873':     {1: 2, 2: 3, 3: 4, 4: 5},
    'Anchor_MedNeXt_N1594':{1: 2, 2: 3, 3: 4, 4: 5},
    'Swin-UNETR':          {1: 2, 2: 3, 3: 4, 4: 5},
    'Swin-UNETR_Phase2':   {1: 2, 2: 3, 3: 4, 4: 5},
    'Swin-UNETR_Phase3':   {1: 2, 2: 3, 3: 4, 4: 5},
    'EnsembleConsensus':        {1: 2, 2: 3, 3: 4, 4: 5},
    'EnsembleConsensus_Phase2': {1: 2, 2: 3, 3: 4, 4: 5},
    'TotalSegmentator':         {6: 2, 19: 3, 18: 4, 20: 5},
}

# Keep ORGAN_MAP as alias for compatibility
ORGAN_MAP = GT_ORGAN_MAP


def remap_prediction_labels(pred_data: np.ndarray, model_name: str) -> np.ndarray:
    """
    Remaps model prediction labels to GT ground truth label IDs.
    """
    model_key = None
    for k in MODEL_LABEL_REMAP.keys():
        if k.lower() == model_name.lower() or model_name.lower().startswith(k.lower()):
            model_key = k
            break
    if not model_key:
        remap = MODEL_LABEL_REMAP.get('MedNeXt', {})
    else:
        remap = MODEL_LABEL_REMAP.get(model_key, {})

    remapped = np.zeros_like(pred_data, dtype=np.int64)
    for pred_label, gt_label in remap.items():
        mask = (pred_data == pred_label)
        remapped[mask] = gt_label
    return remapped

# Expert Radiologist Multi-Phase Mask Propagation Rules
PROPAGATION_MAP = {
    'BDMAP_00242113': 'BDMAP_00242113.seg.nrrd',
    'BDMAP_00242114': 'BDMAP_00242114.seg.nrrd',
    'BDMAP_00242115': 'BDMAP_00242113.seg.nrrd',
    'BDMAP_00242116': 'BDMAP_00242113.seg.nrrd',
    'BDMAP_00242131': 'BDMAP_00242131.seg.nrrd',
    'BDMAP_00242132': 'BDMAP_00242131.seg.nrrd',
    'BDMAP_00242133': 'BDMAP_00242131.seg.nrrd',
    'BDMAP_00242134': 'BDMAP_00242134.seg.nrrd',
    'BDMAP_00242135': 'BDMAP_00242136.seg.nrrd',
    'BDMAP_00242136': 'BDMAP_00242136.seg.nrrd',
    'BDMAP_00394224': 'BDMAP_00394224.seg.nrrd'
}


def compute_gpu_tensor_metrics(gt_tensor, pred_tensor, label_id):
    """
    Computes Dice, IoU (Jaccard), Precision, Sensitivity, and Specificity
    using PyTorch CUDA tensors for maximum speed.
    """
    gt_b = (gt_tensor == label_id)
    pred_b = (pred_tensor == label_id)

    tp = torch.sum(gt_b & pred_b).float()
    fp = torch.sum((~gt_b) & pred_b).float()
    fn = torch.sum(gt_b & (~pred_b)).float()
    tn = torch.sum((~gt_b) & (~pred_b)).float()

    gt_sum = torch.sum(gt_b).float()
    pred_sum = torch.sum(pred_b).float()

    if gt_sum == 0 and pred_sum == 0:
        return {'dice': np.nan, 'iou': np.nan, 'precision': np.nan, 'sensitivity': np.nan, 'specificity': 1.0}

    denom_dice = gt_sum + pred_sum
    dice = float((2.0 * tp / denom_dice).cpu().item()) if denom_dice > 0 else np.nan

    denom_iou = tp + fp + fn
    iou = float((tp / denom_iou).cpu().item()) if denom_iou > 0 else np.nan

    precision = float((tp / (tp + fp)).cpu().item()) if (tp + fp) > 0 else 0.0
    sensitivity = float((tp / (tp + fn)).cpu().item()) if (tp + fn) > 0 else 0.0
    specificity = float((tn / (tn + fp)).cpu().item()) if (tn + fp) > 0 else 1.0

    return {
        'dice': dice,
        'iou': iou,
        'precision': precision,
        'sensitivity': sensitivity,
        'specificity': specificity
    }


def compute_betti_0(binary_mask_np, min_size: int = 20):
    """Compute 0th Betti number (number of 3D connected components)."""
    binary_mask_np = np.asarray(binary_mask_np, dtype=bool).squeeze()
    if binary_mask_np.ndim != 3 or not np.any(binary_mask_np):
        return 0
    from scipy.ndimage import generate_binary_structure
    s = generate_binary_structure(3, 3)
    labeled, num_features = label(binary_mask_np, structure=s)
    if min_size <= 1 or num_features <= 1:
        return int(num_features)
    counts = np.bincount(labeled.ravel())[1:]
    return int(np.sum(counts >= min_size))


def compute_hd95_fast(gt_mask_np, pred_mask_np, voxel_spacing=(1.5, 1.5, 2.0)):
    """Fast EDT-based 95th Percentile Hausdorff Distance with bounding box cropping."""
    gt_mask_np = np.asarray(gt_mask_np, dtype=bool)
    pred_mask_np = np.asarray(pred_mask_np, dtype=bool)
    if not np.any(gt_mask_np) or not np.any(pred_mask_np):
        return np.nan
    if np.array_equal(gt_mask_np, pred_mask_np):
        return 0.0

    # Crop to bounding box of organ masks to speed up distance transform 20x
    combined = gt_mask_np | pred_mask_np
    coords = np.argwhere(combined)
    min_c = np.maximum(0, coords.min(axis=0) - 20)
    max_c = np.minimum(gt_mask_np.shape, coords.max(axis=0) + 21)
    bbox = tuple(slice(min_c[i], max_c[i]) for i in range(3))

    gt_crop = gt_mask_np[bbox]
    pred_crop = pred_mask_np[bbox]

    gt_border = gt_crop ^ binary_erosion(gt_crop)
    pred_border = pred_crop ^ binary_erosion(pred_crop)

    if not np.any(gt_border) or not np.any(pred_border):
        return np.nan

    dt_gt = distance_transform_edt(~gt_border, sampling=voxel_spacing)
    dt_pred = distance_transform_edt(~pred_border, sampling=voxel_spacing)

    hd_gt_to_pred = dt_pred[gt_border]
    hd_pred_to_gt = dt_gt[pred_border]

    if len(hd_gt_to_pred) == 0 or len(hd_pred_to_gt) == 0:
        return np.nan

    return float(max(np.percentile(hd_gt_to_pred, 95), np.percentile(hd_pred_to_gt, 95)))


def find_jhu_dir(given_path):
    """Fallback search for JHU_data_radiologist_corrected in common directories."""
    candidates = [
        given_path,
        "JHU_data_radiologist_corrected",
        "03_Datasets/JHU_data_radiologist_corrected",
        "/mnt/scratch/user/chrsong/mp-factory/JHU_data_radiologist_corrected",
        "/mnt/scratch/user/chrsong/mp-factory/03_Datasets/JHU_data_radiologist_corrected"
    ]
    for c in candidates:
        if c and os.path.exists(c) and os.path.isdir(c):
            return c
    return given_path


def find_ct_file(subject_id):
    """Find native ct.nii.gz file for a given subject ID."""
    clean_id = subject_id.replace('BDMAP_', '')
    short_id = clean_id.lstrip('0')
    search_ids = [subject_id, clean_id, short_id]

    base_dirs = [
        "/mnt/scratch/user/chrsong/mp-factory/CancerVerse_dbox",
        "CancerVerse_dbox",
        "03_Datasets/CancerVerse_dbox"
    ]
    for bdir in base_dirs:
        for sid in search_ids:
            p = os.path.join(bdir, sid, "ct.nii.gz")
            if os.path.exists(p):
                return p

    for sid in search_ids:
        matches = glob.glob(f"/mnt/scratch/user/chrsong/mp-factory/**/{sid}/ct.nii.gz", recursive=True)
        if matches:
            return matches[0]
    return None


def run_gpu_evaluation(jhu_dir, pred_dirs, model_names, out_csv):
    # Check CUDA availability AND compatibility with installed PyTorch
    if torch.cuda.is_available():
        # PyTorch supports sm_50 through sm_90 (including sm_89 for Ada Lovelace / L40S / RTX 6000 Ada)
        try:
            test_t = torch.zeros(1, device="cuda")
            device = torch.device("cuda")
        except Exception as e:
            print(f"[WARNING] CUDA test failed ({e}). Falling back to CPU.")
            device = torch.device("cpu")
    else:
        device = torch.device("cpu")

    print("=" * 70)
    print(f"      GPU-ACCELERATED RADIOLOGIST EVALUATION PIPELINE")
    print(f"      Execution Device: {device}")
    print(f"      JHU Dataset Dir:  {jhu_dir}")
    print("=" * 70)

    jhu_dir = find_jhu_dir(jhu_dir)
    if not os.path.exists(jhu_dir):
        print(f"[CRITICAL ERROR] JHU Radiologist Directory not found: {jhu_dir}")
        sys.exit(1)

    results = []

    for model_name, pred_dir in zip(model_names, pred_dirs):
        if not os.path.exists(pred_dir):
            print(f"[WARNING] Prediction directory for {model_name} does not exist: {pred_dir}. Skipping.")
            continue

        print(f"\n--- Evaluating Model: {model_name} ({pred_dir}) ---")

        for subject_id, nrrd_file in PROPAGATION_MAP.items():
            nrrd_path = os.path.join(jhu_dir, nrrd_file)
            if not os.path.exists(nrrd_path):
                print(f"  [SKIP] Ground truth NRRD missing for {subject_id}: {nrrd_path}")
                continue

            # Derive candidate subject ID strings (e.g., 'BDMAP_00242131', '00242131', '242131')
            clean_id = subject_id.replace('BDMAP_', '')
            short_id = clean_id.lstrip('0')
            id_aliases = [subject_id, clean_id, short_id]

            def is_artifact(p: str) -> bool:
                b = os.path.basename(p).lower()
                exclude_keywords = [
                    "uncertainty", "variance", "entropy", "prob", "confidence",
                    "std", "ct.nii", "raw", "image.nii"
                ]
                return any(k in b for k in exclude_keywords)

            # Discover all candidate files
            all_matches = []
            for key in id_aliases:
                if not key:
                    continue
                found = (
                    glob.glob(os.path.join(pred_dir, f"*{key}*.nii.gz")) +
                    glob.glob(os.path.join(pred_dir, "**", f"*{key}*.nii.gz"), recursive=True) +
                    glob.glob(os.path.join(pred_dir, f"*{key}*.nrrd")) +
                    glob.glob(os.path.join(pred_dir, "**", f"*{key}*.nrrd"), recursive=True)
                )
                for f in found:
                    if f not in all_matches:
                        all_matches.append(f)

            # Filter out known non-segmentation artifacts (uncertainty, probability, raw CT)
            valid_candidates = [p for p in all_matches if not is_artifact(p)]

            pred_path = None
            if valid_candidates:
                # Prioritize based on model family
                is_ensemble = "ensemble" in model_name.lower() or "consensus" in model_name.lower()
                if is_ensemble:
                    consensus = [p for p in valid_candidates if "consensus" in os.path.basename(p).lower()]
                    if consensus:
                        pred_path = consensus[0]

                if not pred_path:
                    # Prefer standard segmentation suffixes
                    preferred = [p for p in valid_candidates if any(s in os.path.basename(p).lower() for s in ["_gi_seg", "_seg", "_mask", "_multiclass", "_autolabel", "_consensus"])]
                    pred_path = preferred[0] if preferred else valid_candidates[0]

            if not pred_path or not os.path.exists(pred_path):
                print(f"  [MISSING] No prediction volume found for {subject_id} in {pred_dir}")
                continue

            try:
                # 1. Load Ground Truth NRRD and reference physical geometry
                gt_data, nrrd_header = nrrd.read(nrrd_path)
                ref_itk = sitk.ReadImage(nrrd_path)
                if 'space directions' in nrrd_header:
                    s_dirs = np.array(nrrd_header['space directions'])
                    voxel_spacing = tuple(float(s) for s in np.linalg.norm(s_dirs, axis=1))
                else:
                    voxel_spacing = tuple(float(s) for s in ref_itk.GetSpacing())

                # 2. Load Model Prediction with Full Image-Coordinate Physical Space Resampling
                pred_itk = sitk.ReadImage(pred_path)
                if pred_itk.GetDimension() == 4:
                    import tempfile
                    pred_nii_4d = nib.load(pred_path)
                    arr_3d = np.asanyarray(pred_nii_4d.dataobj).squeeze()
                    with tempfile.NamedTemporaryFile(suffix=".nii.gz", delete=False) as tf:
                        tmp_3d_path = tf.name
                    try:
                        nib.save(nib.Nifti1Image(arr_3d, pred_nii_4d.affine), tmp_3d_path)
                        pred_itk = sitk.ReadImage(tmp_3d_path)
                    finally:
                        if os.path.exists(tmp_3d_path):
                            os.remove(tmp_3d_path)

                # Check if prediction natively matches reference grid in size, spacing, origin, and direction
                is_exact_match = (
                    pred_itk.GetSize() == ref_itk.GetSize()
                    and np.allclose(pred_itk.GetSpacing(), ref_itk.GetSpacing(), atol=1e-3)
                    and np.allclose(pred_itk.GetOrigin(), ref_itk.GetOrigin(), atol=1e-2)
                    and np.allclose(pred_itk.GetDirection(), ref_itk.GetDirection(), atol=1e-2)
                )

                if is_exact_match:
                    res_itk = pred_itk
                else:
                    # Resample rigorously in physical patient space onto the reference GT grid
                    resampler = sitk.ResampleImageFilter()
                    resampler.SetReferenceImage(ref_itk)
                    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
                    resampler.SetDefaultPixelValue(0)
                    res_itk = resampler.Execute(pred_itk)

                pred_aligned = sitk.GetArrayFromImage(res_itk).transpose(2, 1, 0).astype(np.int64)

                # 5. Unify Rectum (NRRD label 6) with Colon (NRRD label 5) into unified large bowel target
                gt_data[gt_data == 6] = 5

                # 6. Remap prediction labels to match GT label IDs
                pred_data = remap_prediction_labels(pred_aligned, model_name)

                # Load into PyTorch CUDA Tensor
                gt_tensor = torch.from_numpy(gt_data.astype(np.int64)).to(device)
                pred_tensor = torch.from_numpy(pred_data.astype(np.int64)).to(device)

                row = {
                    'model_name': model_name,
                    'subject_id': subject_id,
                    'patient_id': JHU_SCAN_TO_PATIENT_MAP.get(subject_id, subject_id),
                    'source_nrrd': nrrd_file,
                    'pred_path': os.path.basename(pred_path)
                }

                mean_dices = []
                mean_hd95s = []

                for label_id, organ_name in GT_ORGAN_MAP.items():
                    # GPU Tensor Metrics
                    m = compute_gpu_tensor_metrics(gt_tensor, pred_tensor, label_id)
                    
                    gt_mask_np = (gt_data == label_id)
                    pred_mask_np = (pred_data == label_id)

                    # Betti-0 and HD95 with physical voxel spacing
                    gt_b0 = compute_betti_0(gt_mask_np)
                    pred_b0 = compute_betti_0(pred_mask_np)
                    b0_diff = abs(gt_b0 - pred_b0)
                    hd95 = compute_hd95_fast(gt_mask_np, pred_mask_np, voxel_spacing=voxel_spacing)

                    row[f'{organ_name}_dice'] = m['dice']
                    row[f'{organ_name}_iou'] = m['iou']
                    row[f'{organ_name}_sensitivity'] = m['sensitivity']
                    row[f'{organ_name}_hd95'] = hd95
                    row[f'{organ_name}_b0_diff'] = b0_diff

                    if not np.isnan(m['dice']):
                        mean_dices.append(m['dice'])
                    if not np.isnan(hd95):
                        mean_hd95s.append(hd95)

                row['mean_dice'] = np.mean(mean_dices) if mean_dices else np.nan
                row['mean_hd95'] = np.mean(mean_hd95s) if mean_hd95s else np.nan
                results.append(row)

                # Incremental flush to disk so no evaluated subject is ever lost
                out_dir = os.path.dirname(os.path.abspath(out_csv))
                if out_dir:
                    os.makedirs(out_dir, exist_ok=True)
                pd.DataFrame(results).to_csv(out_csv, index=False)

                print(f"  [{subject_id}] Mean Dice: {row['mean_dice']:.4f} | Mean HD95: {row['mean_hd95']:.2f}mm")

                # Clean GPU VRAM
                del gt_tensor, pred_tensor
                if device.type == 'cuda':
                    torch.cuda.empty_cache()

            except Exception as e:
                print(f"  [ERROR] Processing {subject_id} failed: {e}")

    if results:
        out_dir = os.path.dirname(os.path.abspath(out_csv))
        os.makedirs(out_dir, exist_ok=True)
        df = pd.DataFrame(results)
        df.to_csv(out_csv, index=False)
        print("\n" + "=" * 70)
        print(f"      AUDIT COMPLETE! Results saved to: {out_csv}")
        print("=" * 70)
        print("\n--- MODEL PERFORMANCE SUMMARY AGAINST RADIOLOGIST GROUND TRUTH ---")
        summary = df.groupby('model_name')[['mean_dice', 'mean_hd95']].mean()
        print(summary)
    else:
        print("\n[WARNING] No predictions were successfully evaluated.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GPU-Accelerated Evaluation against JHU Radiologist Corrected Set")
    parser.add_argument("--jhu_dir", default="/mnt/scratch/user/chrsong/mp-factory/JHU_data_radiologist_corrected", help="Path to JHU_data_radiologist_corrected directory")
    parser.add_argument("--pred_dirs", nargs="+", required=True, help="List of prediction directories")
    parser.add_argument("--model_names", nargs="+", required=True, help="List of model names corresponding to pred_dirs")
    parser.add_argument("--out_csv", default="/mnt/scratch/user/chrsong/mp-factory/results/jhu_radiologist_gpu_audit_summary.csv", help="Output summary CSV path")
    args = parser.parse_args()

    run_gpu_evaluation(args.jhu_dir, args.pred_dirs, args.model_names, args.out_csv)
