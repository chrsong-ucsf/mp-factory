"""
evaluate_multi_model_ensemble.py

Multi-Model Deep Ensemble Evaluation, Consensus Assembly, and Automated Data Cleansing.

This script:
  1. Loads multi-organ segmentation masks or softmax probability maps from N independent models.
  2. Computes a Diversity-Promoting Weighting Strategy via a pairwise inter-model Dice similarity matrix.
  3. Generates voxel-wise Spatial Predictive Uncertainty Heatmaps (entropy/variance across models).
  4. Assembles a weighted consensus "pseudo-ground truth" mask (<subject_id>_consensus.nii.gz).
  5. Evaluates model and consensus quality via Dice, IoU, HD95, Betti-0 Count Difference (|Δβ0|), ARI, and VOI.
  6. Routes scans into CLEAN_HIGH_CONFIDENCE, WEAK_COARSE, or NOISE_REJECT buckets
     for fully-automated data cleansing (no human-in-the-loop radiologist review).
  7. Exports per-bucket dataset splits (+ a combined CLEAN+WEAK train pool and a
     JSON manifest) for downstream Phase-2 teacher-student distillation.

Strict triage rules (see triage_case / the NOISE_*/CLEAN_* module constants):
  NOISE_REJECT          : |Δβ0| > 5  OR  mean Dice < 0.50  OR  mean entropy > 0.15
  CLEAN_HIGH_CONFIDENCE : consensus Dice >= 0.82 AND inter-model Dice >= 0.85 AND |Δβ0| <= 2
  WEAK_COARSE           : otherwise (coarse / partially labeled)

Usage:
  python evaluate_multi_model_ensemble.py \
    --pred_dirs /path/to/totalseg_masks /path/to/mednext_predictions /path/to/swin_unetr_predictions \
    --model_names TotalSeg MedNeXt Swin-UNETR \
    --out_dir /path/to/results/ensemble_out \
    --out_csv /path/to/results/ensemble_audit_summary.csv \
    --splits_dir /path/to/results/dataset_splits
"""

import os
import sys
import glob
import re
import json
import argparse
import gc
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import label, binary_erosion, distance_transform_edt, zoom
from scipy.stats import entropy

# NOTE: nibabel, scikit-image, scikit-learn, and nilearn are imported lazily
# inside the functions that need them (evaluate_subject / compute_clustering_metrics)
# so that the dependency-light, pure triage + dataset-split logic
# (triage_case / export_dataset_splits) can be imported and unit-tested in
# environments that only ship numpy/pandas.

ORGAN_MAP = {
    1: 'stomach',
    2: 'duodenum',
    3: 'small_bowel',
    4: 'colon'
}

import hashlib
import sys
_eval_dir = os.path.dirname(os.path.abspath(__file__))
if _eval_dir not in sys.path:
    sys.path.insert(0, _eval_dir)
from schema_mapping import (
    normalize_to_gi_classes,
    resample_label_to_reference,
    check_physical_overlap,
    GI_IGNORE_INDEX,
)


def compute_input_fingerprint(subject_id: str, model_files: list, model_names: list = None, schema_version: str = "gi_v2") -> str:
    """Cryptographic hash streaming full file contents of all model files and probability sidecars (F05)."""
    h = hashlib.sha256()
    names_str = ",".join(model_names) if model_names else ",".join([os.path.basename(p) for p in model_files])
    h.update(f"{subject_id}|{schema_version}|{names_str}|".encode("utf-8"))
    for p in model_files:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing required model file for ensemble fingerprint: {p}")
        h.update(f"{p}:{os.path.getsize(p)}:".encode("utf-8"))
        with open(p, 'rb') as f:
            while chunk := f.read(1048576):
                h.update(chunk)
        prob_p = p.replace('_gi_seg.nii.gz', '_gi_probs.npz') if p.endswith('_gi_seg.nii.gz') else None
        if prob_p and os.path.exists(prob_p):
            h.update(f"{prob_p}:{os.path.getsize(prob_p)}:".encode("utf-8"))
            with open(prob_p, 'rb') as pf:
                while pchunk := pf.read(1048576):
                    h.update(pchunk)
    return h.hexdigest()


def normalize_prediction_mask(mask: np.ndarray, model_name: str) -> np.ndarray:
    """
    Normalizes a model prediction mask into standard 4-class GI labels:
      1: stomach, 2: duodenum, 3: small_bowel, 4: colon
    """
    return normalize_to_gi_classes(mask, model_name=model_name)

# ---------------------------------------------------------------------------
# Automated Data-Cleansing Triage Thresholds (strict, no radiologist-in-loop)
# ---------------------------------------------------------------------------
# Strict binning rules for the 3D multi-organ GI consensus audit. A scan that
# trips ANY hard-rejection gate is discarded from the training pool regardless
# of other agreement signals, because a topologically broken / fragmented
# pseudo-label poisons Phase-2 teacher-student distillation.
#
#   NOISE_REJECT            : |Δβ0| > 5  OR  mean Dice < 0.50  OR  entropy > 0.15
#   CLEAN_HIGH_CONFIDENCE   : consensus Dice ≥ 0.82 AND inter-model Dice ≥ 0.85
#                             AND |Δβ0| ≤ 2   (high inter-rater + topological agreement)
#   WEAK_COARSE             : everything else (coarse / partially labeled) ->
#                             usable via hard-threshold ignore-class boundary masking
NOISE_BETTI_DIFF_MAX  = 5     # |Δβ0| strictly greater than this -> NOISE_REJECT
NOISE_DICE_MIN        = 0.50  # mean consensus Dice strictly below this -> NOISE_REJECT
NOISE_UNCERTAINTY_MAX = 0.15  # mean predictive entropy above this -> NOISE_REJECT

CLEAN_DICE_MIN        = 0.82  # consensus Dice must be >= this to be CLEAN
CLEAN_INTER_MODEL_MIN = 0.85  # inter-model Dice must be >= this to be CLEAN
CLEAN_BETTI_DIFF_MAX  = 2     # |Δβ0| must be <= this to be CLEAN

TRIAGE_ACTIONS = {
    'NOISE_REJECT':          'Auto-Exclude (Discard from Training Pool)',
    'CLEAN_HIGH_CONFIDENCE': 'Auto-Approve for GKD Distillation & VAE',
    'WEAK_COARSE':           'Apply Hard Thresholding (Set Conflicting Pixels to Ignore Class)',
}


def triage_case(mean_consensus_dice, mean_inter_model_dice, max_betti_diff,
                mean_uncertainty, total_foreground_voxels=None, total_foreground_components=None):
    """Strict automated data-cleansing triage for one audited scan.

    Pure function (no I/O) so it can be unit-tested and reused by the merge /
    analysis utilities. Rules are evaluated top-down; the first match wins.

      0. EMPTY / ZERO-FOREGROUND REJECTION -- hard foreground eligibility gate:
         A scan with zero foreground voxels or zero foreground components across
         all organs contains no GI anatomy supervision and MUST NOT qualify as
         clean or weak training data. Triaged directly to NOISE_REJECT.
      1. NOISE_REJECT  -- HARD topological / agreement failure gate. Dumped so
         the scan cannot poison the training pool:
             |Δβ0| > NOISE_BETTI_DIFF_MAX        (fragmented / broken topology)
          OR mean Dice < NOISE_DICE_MIN          (models disagree with consensus)
          OR mean predictive entropy > NOISE_UNCERTAINTY_MAX
      2. CLEAN_HIGH_CONFIDENCE -- high inter-rater + topological agreement:
             consensus Dice >= CLEAN_DICE_MIN
         AND inter-model Dice >= CLEAN_INTER_MODEL_MIN
         AND |Δβ0| <= CLEAN_BETTI_DIFF_MAX
      3. WEAK_COARSE -- everything else (coarse / partially labeled): kept and
         auto-labeled with hard-threshold ignore-class boundary masking.

    Returns (triage_category, action).
    """
    if (total_foreground_voxels is not None and total_foreground_voxels == 0) or \
       (total_foreground_components is not None and total_foreground_components == 0):
        category = 'NOISE_REJECT'
        return category, 'Auto-Exclude (Zero Foreground Components / Empty Consensus)'

    if (max_betti_diff > NOISE_BETTI_DIFF_MAX
            or mean_consensus_dice < NOISE_DICE_MIN
            or mean_uncertainty > NOISE_UNCERTAINTY_MAX):
        category = 'NOISE_REJECT'
    elif (mean_consensus_dice >= CLEAN_DICE_MIN
            and mean_inter_model_dice >= CLEAN_INTER_MODEL_MIN
            and max_betti_diff <= CLEAN_BETTI_DIFF_MAX):
        category = 'CLEAN_HIGH_CONFIDENCE'
    else:
        category = 'WEAK_COARSE'
    return category, TRIAGE_ACTIONS[category]


def compute_betti_0(binary_mask, min_size: int = 20):
    """Compute 0th Betti number (number of 3D connected components).
    
    Filters out noise specks smaller than min_size voxels to prevent spurious
    1-voxel artifacts from artificially inflating topological component counts.
    Uses 26-connectivity for 3D abdominal anatomy.
    """
    binary_mask = np.asarray(binary_mask, dtype=bool).squeeze()
    if binary_mask.ndim != 3 or not np.any(binary_mask):
        return 0
    from scipy.ndimage import generate_binary_structure
    s = generate_binary_structure(3, 3)
    labeled, num_features = label(binary_mask, structure=s)
    if min_size <= 1 or num_features <= 1:
        return int(num_features)
    counts = np.bincount(labeled.ravel())[1:]
    return int(np.sum(counts >= min_size))


def get_border_and_edt(mask, voxel_spacing):
    """Compute surface border and Euclidean Distance Transform (sampling=voxel_spacing)."""
    mask_b = np.asarray(mask, dtype=bool)
    if not np.any(mask_b):
        return None, None
    border = mask_b ^ binary_erosion(mask_b)
    if not np.any(border):
        return None, None
    dt = distance_transform_edt(~border, sampling=voxel_spacing)
    return border, dt


def compute_hd95_fast(gt_mask, pred_mask, voxel_spacing=(1.5, 1.5, 2.0),
                      gt_border=None, dt_gt=None, pred_border=None, dt_pred=None):
    """Fast EDT-based 95th Percentile Hausdorff Distance with optional precomputed EDTs."""
    if not np.any(gt_mask) or not np.any(pred_mask):
        return np.nan
    if np.array_equal(gt_mask, pred_mask):
        return 0.0

    if gt_border is None or dt_gt is None:
        gt_border, dt_gt = get_border_and_edt(gt_mask, voxel_spacing)
    if pred_border is None or dt_pred is None:
        pred_border, dt_pred = get_border_and_edt(pred_mask, voxel_spacing)

    if gt_border is None or dt_gt is None or pred_border is None or dt_pred is None:
        return np.nan

    hd_gt_to_pred = dt_pred[gt_border]
    hd_pred_to_gt = dt_gt[pred_border]

    if len(hd_gt_to_pred) == 0 or len(hd_pred_to_gt) == 0:
        return np.nan

    return float(max(np.percentile(hd_gt_to_pred, 95), np.percentile(hd_pred_to_gt, 95)))


def adjusted_rand_score_fast(labels_true, labels_pred):
    """Pure NumPy implementation of Adjusted Rand Index."""
    labels_true = np.asarray(labels_true)
    labels_pred = np.asarray(labels_pred)
    n = len(labels_true)
    if n == 0:
        return 1.0

    classes_true, idx_true = np.unique(labels_true, return_inverse=True)
    classes_pred, idx_pred = np.unique(labels_pred, return_inverse=True)
    n_classes_true = len(classes_true)
    n_classes_pred = len(classes_pred)

    if n_classes_true <= 1 and n_classes_pred <= 1:
        return 1.0

    contingency = np.zeros((n_classes_true, n_classes_pred), dtype=np.int64)
    np.add.at(contingency, (idx_true, idx_pred), 1)

    sum_comb_c = float(np.sum(contingency * (contingency - 1) // 2))
    sum_a = np.sum(contingency, axis=1)
    sum_b = np.sum(contingency, axis=0)
    sum_comb_a = float(np.sum(sum_a * (sum_a - 1) // 2))
    sum_comb_b = float(np.sum(sum_b * (sum_b - 1) // 2))

    total_pairs = float(n * (n - 1) // 2)
    if total_pairs == 0:
        return 1.0

    expected_index = (sum_comb_a * sum_comb_b) / total_pairs
    max_index = (sum_comb_a + sum_comb_b) / 2.0

    denominator = max_index - expected_index
    if denominator == 0:
        return 1.0
    return float((sum_comb_c - expected_index) / denominator)


def compute_clustering_metrics(gt_arr, pred_arr):
    """Compute Adjusted Rand Index (ARI) and Variation of Information (VOI)."""
    try:
        from skimage.metrics import variation_of_information
        gt_flat = gt_arr.ravel()[::50]
        pred_flat = pred_arr.ravel()[::50]

        ari = adjusted_rand_score_fast(gt_flat, pred_flat)
        split, merge = variation_of_information(gt_flat, pred_flat)
        voi = split + merge
        return float(ari), float(voi)
    except Exception:
        return np.nan, np.nan


def compute_classification_metrics(gt_mask, pred_mask):
    """Compute Precision, Sensitivity (Recall), and Specificity."""
    tp = np.sum(gt_mask & pred_mask)
    fp = np.sum((~gt_mask) & pred_mask)
    fn = np.sum(gt_mask & (~pred_mask))
    tn = np.sum((~gt_mask) & (~pred_mask))

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else (1.0 if np.sum(gt_mask) == 0 and np.sum(pred_mask) == 0 else 0.0)
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else (1.0 if np.sum(gt_mask) == 0 and np.sum(pred_mask) == 0 else 0.0)
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 1.0

    return precision, sensitivity, specificity


def compute_volumetric_metrics(gt_mask, pred_mask, voxel_spacing=(1.5, 1.5, 2.0)):
    """Compute Volumetric Overlap Error (VOE) and Relative Voxel Difference (RVD)."""
    v_gt = float(np.sum(gt_mask)) * np.prod(voxel_spacing) / 1000.0  # in mL
    v_pred = float(np.sum(pred_mask)) * np.prod(voxel_spacing) / 1000.0  # in mL

    intersection = np.sum(gt_mask & pred_mask)
    union = np.sum(gt_mask | pred_mask)

    voe = float(1.0 - (intersection / union)) if union > 0 else (0.0 if v_gt == 0 and v_pred == 0 else 1.0)
    rvd = float((v_pred - v_gt) / v_gt) if v_gt > 0 else (0.0 if v_pred == 0 else np.nan)

    return voe, rvd, v_gt, v_pred


def compute_surface_metrics(gt_mask, pred_mask, voxel_spacing=(1.5, 1.5, 2.0), tolerance_mm=2.0,
                            gt_border=None, dt_gt=None, pred_border=None, dt_pred=None):
    """Compute Average Surface Distance (ASD) and Normalized Surface Distance (NSD) with optional precomputed EDTs."""
    if not np.any(gt_mask) or not np.any(pred_mask):
        return np.nan, np.nan
    if np.array_equal(gt_mask, pred_mask):
        return 0.0, 1.0

    if gt_border is None or dt_gt is None:
        gt_border, dt_gt = get_border_and_edt(gt_mask, voxel_spacing)
    if pred_border is None or dt_pred is None:
        pred_border, dt_pred = get_border_and_edt(pred_mask, voxel_spacing)

    if gt_border is None or dt_gt is None or pred_border is None or dt_pred is None:
        return np.nan, np.nan

    dist_gt_to_pred = dt_pred[gt_border]
    dist_pred_to_gt = dt_gt[pred_border]

    asd = float(0.5 * (np.mean(dist_gt_to_pred) + np.mean(dist_pred_to_gt)))

    # NSD: fraction of surface points within tolerance_mm
    nsd_gt = np.mean(dist_gt_to_pred <= tolerance_mm)
    nsd_pred = np.mean(dist_pred_to_gt <= tolerance_mm)
    nsd = float(0.5 * (nsd_gt + nsd_pred))

    return asd, nsd


def compute_composite_score(dice, hd95, max_hd_cap=50.0):
    """
    UW-Madison GI Tract Benchmark Composite Score:
    Score = 0.4 * Dice + 0.6 * max(0, 1.0 - HD95 / max_hd_cap)
    """
    if np.isnan(hd95):
        hd_part = 0.0
    else:
        hd_part = max(0.0, 1.0 - (hd95 / max_hd_cap))
    return float(0.4 * dice + 0.6 * hd_part)


def compute_ece(probs, true_labels, n_bins=10):
    """Compute Expected Calibration Error (ECE)."""
    if isinstance(probs, torch.Tensor):
        probs = probs.cpu().numpy()
    if isinstance(true_labels, torch.Tensor):
        true_labels = true_labels.cpu().numpy()

    confidences = np.max(probs, axis=0).ravel()
    predictions = np.argmax(probs, axis=0).ravel()
    accuracies = (predictions == true_labels.ravel())

    # Subsample 1 in 50 for speed
    confidences = confidences[::50]
    accuracies = accuracies[::50]

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        bin_lower, bin_upper = bin_boundaries[i], bin_boundaries[i+1]
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = np.mean(in_bin)

        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(accuracies[in_bin])
            avg_confidence_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(accuracy_in_bin - avg_confidence_in_bin) * prop_in_bin

    return float(ece)


def compute_diversity_weights(model_masks):
    """
    Computes diversity-promoting weights for N models based on pairwise Dice similarity.
    Models making redundant errors receive lower relative weights.
    """
    num_models = len(model_masks)
    if num_models == 1:
        return np.array([1.0])

    dice_matrix = np.ones((num_models, num_models))
    for i in range(num_models):
        for j in range(i + 1, num_models):
            m1 = model_masks[i] > 0
            m2 = model_masks[j] > 0
            intersection = np.sum(m1 & m2)
            total = np.sum(m1) + np.sum(m2)
            d = (2.0 * intersection) / total if total > 0 else 1.0
            dice_matrix[i, j] = d
            dice_matrix[j, i] = d

    # Mean redundancy per model (excluding self)
    mean_redundancy = (np.sum(dice_matrix, axis=1) - 1.0) / (num_models - 1 + 1e-7)
    diversity = np.clip(1.0 - mean_redundancy, 0.05, 1.0)
    weights = diversity / np.sum(diversity)
    return weights


def compute_spatial_uncertainty(prob_maps):
    """
    Computes voxel-wise predictive entropy across N models:
    H = - sum_c p_c log(p_c)
    """
    avg_probs = np.mean(prob_maps, axis=0)
    epsilon = 1e-7
    clamped_probs = np.clip(avg_probs, epsilon, 1.0 - epsilon)
    if avg_probs.ndim == 4:  # (Classes, X, Y, Z)
        ent = -np.sum(clamped_probs * np.log2(clamped_probs), axis=0)
    else:  # Binary (X, Y, Z)
        ent = -(clamped_probs * np.log2(clamped_probs) + (1.0 - clamped_probs) * np.log2(1.0 - clamped_probs))
    return ent


def evaluate_subject(subject_id, model_files, model_names, out_dir):
    """Processes a single subject scan across all available models."""
    import nibabel as nib

    res = {'subject_id': subject_id, 'num_models': len(model_files)}

    consensus_path = os.path.join(out_dir, f"{subject_id}_consensus.nii.gz")
    uncertainty_path = os.path.join(out_dir, f"{subject_id}_uncertainty.nii.gz")

    try:
        loaded_masks = []   # list of np.uint8 arrays in reference voxel grid
        loaded_niis  = []   # parallel list of nibabel NIfTI images
        model_affines = []  # parallel native affines preserved for probability fallback
        affine       = None
        ref_nii      = None  # reference voxel grid = first model file
        ref_affine   = None
        ref_shape    = None
        ref_spacing  = (1.5, 1.5, 2.0)

        for idx, fpath in enumerate(model_files):
            nii = nib.load(fpath)
            arr = np.asanyarray(nii.dataobj).squeeze()
            if arr.ndim == 4:
                arr = arr[0]
            elif arr.ndim == 2:
                arr = arr[:, :, np.newaxis]
            elif arr.ndim > 3:
                arr = arr.squeeze()

            if ref_nii is None:
                ref_nii = nii
                ref_affine = nii.affine
                ref_shape = arr.shape
                affine = ref_affine
                try:
                    ref_spacing = tuple(float(s) for s in np.sqrt(np.sum(nii.affine[:3, :3] ** 2, axis=0)))
                except Exception:
                    ref_spacing = (1.5, 1.5, 2.0)

            m_name = model_names[idx] if idx < len(model_names) else ""

            # 1. Canonical schema mapping (TotalSeg v1/v2, BDMAP, GI classes)
            norm_arr = normalize_to_gi_classes(arr, model_name=m_name)

            # 2. Physical world coordinate alignment
            aligned_arr = resample_label_to_reference(
                norm_arr, nii.affine, ref_affine, ref_shape
            )

            loaded_masks.append(aligned_arr)
            loaded_niis.append(nii)
            model_affines.append(nii.affine.copy())

        model_masks = np.stack(loaded_masks, axis=0)  # (N_models, X, Y, Z)

        # 1. Diversity Weights
        weights = compute_diversity_weights(model_masks)
        for name, w in zip(model_names, weights):
            res[f'weight_{name}'] = round(float(w), 4)

        # 2. Always build per-model probability tensors — required for ECE even when
        #    consensus/uncertainty files already exist (skip_saving=True on resume).
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        weights_t = torch.tensor(weights, dtype=torch.float32, device=device)

        one_hot_tensors = []
        support_tensors = []
        for i in range(len(model_files)):
            m = model_masks[i]
            fpath = model_files[i]
            prob_path = fpath.replace('_gi_seg.nii.gz', '_gi_probs.npz') if fpath.endswith('_gi_seg.nii.gz') else None
            prob_loaded = False
            supp_arr = None
            if prob_path and os.path.exists(prob_path):
                try:
                    npz = np.load(prob_path, allow_pickle=True)
                    if 'probs' in npz and np.all(np.isfinite(npz['probs'])):
                        probs = npz['probs'].astype(np.float32)
                        if probs.ndim == 3:
                            probs = probs[np.newaxis, ...]

                        # Geometry validation contract: require explicit verified affine or match segmentation
                        if 'affine' in npz:
                            prob_affine = npz['affine']
                        elif probs.shape[1:] == loaded_niis[i].shape[:3]:
                            prob_affine = model_affines[i]
                        elif probs.shape[1:] == model_masks[i].shape:
                            prob_affine = ref_affine
                        else:
                            raise ValueError(f"Legacy probability archive {prob_path} lacks verified geometry metadata and does not match segmentation shape.")

                        # Handle channel order if declared
                        if 'channel_order' in npz:
                            c_order = list(npz['channel_order'])
                            if c_order != [0, 1, 2, 3, 4] and len(c_order) == 5:
                                probs = probs[c_order]

                        # Ingest explicit spatial support mask if available
                        if 'support_mask' in npz:
                            supp_arr = npz['support_mask'].astype(np.uint8)
                        else:
                            supp_arr = (np.sum(probs[1:], axis=0) > 1e-4).astype(np.uint8)

                        if probs.shape[1:] != ref_shape or not np.allclose(prob_affine, ref_affine, atol=1e-3):
                            resampled_channels = []
                            for c_idx in range(probs.shape[0]):
                                ch_res = resample_label_to_reference(
                                    probs[c_idx], prob_affine, ref_affine, ref_shape, order=1, cval=0.0
                                )
                                resampled_channels.append(ch_res)
                            probs = np.stack(resampled_channels, axis=0)
                            if supp_arr is not None:
                                supp_arr = resample_label_to_reference(
                                    supp_arr, prob_affine, ref_affine, ref_shape, order=0, cval=0.0
                                ).astype(np.uint8)

                        probs = np.clip(probs, 0.0, 1.0)
                        sum_p = np.sum(probs, axis=0, keepdims=True)
                        probs = np.where(sum_p > 0, probs / (sum_p + 1e-7), probs)
                        t = torch.tensor(probs, dtype=torch.float32, device=device)
                        prob_loaded = True
                except Exception as pe:
                    print(f"  [Probability Grid Warning] {model_names[i]}: {pe}. Using one-hot native mask.")

            if not prob_loaded:
                m_clamped = np.where((m >= 0) & (m < 5), m, 0)
                m_t = torch.tensor(m_clamped, dtype=torch.long, device=device)
                t = torch.zeros((5,) + m.shape, dtype=torch.float32, device=device)
                t.scatter_(0, m_t.unsqueeze(0), 1.0)
                supp_arr = np.ones(ref_shape, dtype=np.uint8)

            if supp_arr is None:
                supp_arr = np.ones(ref_shape, dtype=np.uint8)

            one_hot_tensors.append(t)
            support_tensors.append(torch.tensor(supp_arr, dtype=torch.float32, device=device))

        one_hot_stack = torch.stack(one_hot_tensors, dim=0)  # (N_models, 5, X, Y, Z)
        support_stack = torch.stack(support_tensors, dim=0)  # (N_models, X, Y, Z)

        # GPU Per-Voxel Active-Support Weight Normalization
        # supported_weight_sum(x) = sum_m(w_m * support_m(x))
        # normalized_weight_m(x) = (w_m * support_m(x)) / supported_weight_sum(x)
        weights_expanded = weights_t.view(-1, 1, 1, 1)
        weighted_support = weights_expanded * support_stack
        supported_weight_sum = weighted_support.sum(dim=0, keepdim=True)  # (1, X, Y, Z)

        normalized_weights = torch.where(
            supported_weight_sum > 0,
            weighted_support / (supported_weight_sum + 1e-7),
            torch.zeros_like(weighted_support)
        )  # (N_models, X, Y, Z)

        norm_weights_5 = normalized_weights.unsqueeze(1)  # (N_models, 1, X, Y, Z)
        consensus_probs_t = (one_hot_stack * norm_weights_5).sum(dim=0)  # (5, X, Y, Z)
        consensus_mask_t = torch.argmax(consensus_probs_t, dim=0).to(torch.uint8)  # (X, Y, Z)

        # Spatial support indicator: at least one model covers voxel x
        consensus_support_t = (supported_weight_sum.squeeze(0) > 0).to(torch.uint8)  # (X, Y, Z)

        # 3. GPU Spatial Uncertainty Heatmap (Shannon Entropy) over actively supported voxels
        epsilon = 1e-7
        clamped = torch.clamp(consensus_probs_t, epsilon, 1.0 - epsilon)
        uncertainty_t = -(clamped * torch.log2(clamped)).sum(dim=0)  # (X, Y, Z)

        # Mask out-of-support regions from uncertainty and assign 0 mask
        uncertainty_t = torch.where(consensus_support_t > 0, uncertainty_t, torch.tensor(float("nan"), device=device))
        consensus_mask_t = torch.where(consensus_support_t > 0, consensus_mask_t, torch.tensor(0, dtype=torch.uint8, device=device))

        consensus_mask = consensus_mask_t.cpu().numpy()
        uncertainty_map = uncertainty_t.cpu().numpy()
        consensus_support = consensus_support_t.cpu().numpy()

        # Atomic saving with SHA256 validation
        os.makedirs(out_dir, exist_ok=True)
        tmp_cons = f"{consensus_path}.tmp.{os.getpid()}.nii.gz"
        tmp_unc  = f"{uncertainty_path}.tmp.{os.getpid()}.nii.gz"
        consensus_support_path = consensus_path.replace("_consensus.nii.gz", "_consensus_support.nii.gz")
        tmp_supp = f"{consensus_support_path}.tmp.{os.getpid()}.nii.gz"

        nib.save(nib.Nifti1Image(consensus_mask, affine=affine), tmp_cons)
        nib.save(nib.Nifti1Image(uncertainty_map.astype(np.float32), affine=affine), tmp_unc)
        nib.save(nib.Nifti1Image(consensus_support, affine=affine), tmp_supp)

        os.replace(tmp_cons, consensus_path)
        os.replace(tmp_unc, uncertainty_path)
        os.replace(tmp_supp, consensus_support_path)

        with open(consensus_path, "rb") as f_c:
            cons_sha = hashlib.sha256(f_c.read()).hexdigest()
        with open(uncertainty_path, "rb") as f_u:
            unc_sha = hashlib.sha256(f_u.read()).hexdigest()
        res['consensus_sha256'] = cons_sha
        res['uncertainty_sha256'] = unc_sha
        res['input_fingerprint'] = compute_input_fingerprint(subject_id, model_files, model_names=model_names)

        valid_unc = uncertainty_map[consensus_support > 0]
        if len(valid_unc) > 0:
            res['mean_uncertainty'] = round(float(np.mean(valid_unc)), 4)
            res['max_uncertainty'] = round(float(np.max(valid_unc)), 4)
        else:
            res['mean_uncertainty'] = 0.0
            res['max_uncertainty'] = 0.0

        # 4. Metric Audit per organ against Consensus
        eval_dices = []
        eval_ious = []
        eval_inter_model_dices = []
        max_betti_diff = 0

        for organ_id, organ_name in ORGAN_MAP.items():
            cons_o = (consensus_mask == organ_id)
            betti_cons = compute_betti_0(cons_o)
            cons_border, dt_cons = get_border_and_edt(cons_o, ref_spacing)
            res[f'{organ_name}_betti_consensus'] = betti_cons

            organ_dices = []
            organ_ious = []
            organ_betti_diffs = []

            for i, name in enumerate(model_names):
                m_o = (model_masks[i] == organ_id)
                m_border, dt_m = get_border_and_edt(m_o, ref_spacing)
                intersection = np.sum(cons_o & m_o)
                total = np.sum(cons_o) + np.sum(m_o)
                union = total - intersection

                if total > 0:
                    d = (2.0 * intersection) / total
                    iou = intersection / union if union > 0 else 0.0
                else:
                    d = np.nan
                    iou = np.nan

                hd95 = compute_hd95_fast(cons_o, m_o, voxel_spacing=ref_spacing,
                                         gt_border=cons_border, dt_gt=dt_cons,
                                         pred_border=m_border, dt_pred=dt_m)
                betti_m = compute_betti_0(m_o)
                b_diff = abs(betti_cons - betti_m)
                prec, sens, spec = compute_classification_metrics(cons_o, m_o)
                voe, rvd, v_cons, v_m = compute_volumetric_metrics(cons_o, m_o, voxel_spacing=ref_spacing)
                asd, nsd = compute_surface_metrics(cons_o, m_o, voxel_spacing=ref_spacing,
                                                   gt_border=cons_border, dt_gt=dt_cons,
                                                   pred_border=m_border, dt_pred=dt_m)
                composite = compute_composite_score(d, hd95)

                res[f'{organ_name}_dice_{name}'] = round(float(d), 4) if not np.isnan(d) else np.nan
                res[f'{organ_name}_iou_{name}'] = round(float(iou), 4) if not np.isnan(iou) else np.nan
                res[f'{organ_name}_hd95_{name}'] = round(float(hd95), 2) if not np.isnan(hd95) else np.nan
                res[f'{organ_name}_precision_{name}'] = round(float(prec), 4)
                res[f'{organ_name}_sensitivity_{name}'] = round(float(sens), 4)
                res[f'{organ_name}_specificity_{name}'] = round(float(spec), 4)
                res[f'{organ_name}_voe_{name}'] = round(float(voe), 4)
                res[f'{organ_name}_rvd_{name}'] = round(float(rvd), 4) if not np.isnan(rvd) else np.nan
                res[f'{organ_name}_asd_{name}'] = round(float(asd), 2) if not np.isnan(asd) else np.nan
                res[f'{organ_name}_nsd_{name}'] = round(float(nsd), 4) if not np.isnan(nsd) else np.nan
                res[f'{organ_name}_composite_{name}'] = round(float(composite), 4) if not np.isnan(composite) else np.nan
                res[f'{organ_name}_betti_diff_{name}'] = b_diff

                if not np.isnan(d):
                    organ_dices.append(d)
                if not np.isnan(iou):
                    organ_ious.append(iou)
                organ_betti_diffs.append(b_diff)

            # Pairwise inter-model Dice (eliminates circular model-vs-consensus bias)
            organ_inter_model_dices = []
            if len(model_names) > 1:
                for i in range(len(model_names)):
                    for j in range(i + 1, len(model_names)):
                        m_i = (model_masks[i] == organ_id)
                        m_j = (model_masks[j] == organ_id)
                        intersection_ij = np.sum(m_i & m_j)
                        total_ij = np.sum(m_i) + np.sum(m_j)
                        if total_ij > 0:
                            d_ij = (2.0 * intersection_ij) / total_ij
                            organ_inter_model_dices.append(d_ij)
            else:
                if np.sum(model_masks[0] == organ_id) > 0:
                    organ_inter_model_dices = [1.0]

            if organ_inter_model_dices:
                mean_organ_inter_model_dice = float(np.mean(organ_inter_model_dices))
                res[f'{organ_name}_inter_model_dice'] = round(mean_organ_inter_model_dice, 4)
                eval_inter_model_dices.append(mean_organ_inter_model_dice)
            else:
                res[f'{organ_name}_inter_model_dice'] = np.nan

            if organ_dices:
                mean_org_dice = float(np.mean(organ_dices))
                res[f'{organ_name}_mean_dice'] = round(mean_org_dice, 4)
                eval_dices.append(mean_org_dice)
            else:
                res[f'{organ_name}_mean_dice'] = np.nan

            if organ_ious:
                mean_org_iou = float(np.mean(organ_ious))
                res[f'{organ_name}_mean_iou'] = round(mean_org_iou, 4)
                eval_ious.append(mean_org_iou)
            else:
                res[f'{organ_name}_mean_iou'] = np.nan

            res[f'{organ_name}_max_betti_diff'] = max(organ_betti_diffs)
            max_betti_diff = max(max_betti_diff, max(organ_betti_diffs))

        # Overall partition clustering metrics and ECE calibration across models vs consensus
        for i, name in enumerate(model_names):
            ari, voi = compute_clustering_metrics(consensus_mask, model_masks[i])
            ece = compute_ece(one_hot_stack[i], consensus_mask)
            res[f'ari_{name}'] = round(ari, 4)
            res[f'voi_{name}'] = round(voi, 4)
            res[f'ece_{name}'] = round(ece, 4)

        total_fg_voxels = int(np.sum(consensus_mask > 0))
        total_fg_components = sum(res.get(f'{organ_name}_betti_consensus', 0) for organ_name in ORGAN_MAP.values())
        res['total_foreground_voxels'] = total_fg_voxels
        res['total_foreground_components'] = total_fg_components

        res['mean_consensus_dice'] = round(float(np.mean(eval_dices)), 4) if eval_dices else 0.0
        res['mean_consensus_iou'] = round(float(np.mean(eval_ious)), 4) if eval_ious else 0.0
        res['mean_inter_model_dice'] = round(float(np.mean(eval_inter_model_dices)), 4) if eval_inter_model_dices else 0.0
        res['max_betti_diff'] = max_betti_diff

        # 5. Categorization / Triage Logic (Automated Data Cleansing)
        category, action = triage_case(
            mean_consensus_dice=res['mean_consensus_dice'],
            mean_inter_model_dice=res['mean_inter_model_dice'],
            max_betti_diff=res['max_betti_diff'],
            mean_uncertainty=res['mean_uncertainty'],
            total_foreground_voxels=res['total_foreground_voxels'],
            total_foreground_components=res['total_foreground_components'],
        )
        res['triage_category'] = category
        res['action'] = action

        res['status'] = 'SUCCESS'

    except Exception as e:
        res['status'] = f'ERROR: {str(e)}'

    try:
        del loaded_masks
    except (NameError, UnboundLocalError):
        pass
    try:
        del model_masks
    except (NameError, UnboundLocalError):
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def _eval_subject_wrapper(args_tuple):
    """Wrapper function for multiprocessing.Pool."""
    sub_id, mfiles, model_names, out_dir = args_tuple
    try:
        return evaluate_subject(sub_id, mfiles, model_names, out_dir)
    except Exception as e:
        return {'subject_id': sub_id, 'status': f'ERROR: {str(e)}'}


# Machine-readable triage category -> split file stem
SPLIT_STEMS = {
    'CLEAN_HIGH_CONFIDENCE': 'clean_high_confidence',
    'WEAK_COARSE':           'weak_coarse',
    'NOISE_REJECT':          'noise_reject',
}
# Categories that survive cleansing and feed Phase-2 distillation training.
# CLEAN is used directly; WEAK is opt-in with ignore-index boundary masking.
TRAIN_POOL_CATEGORIES = ['CLEAN_HIGH_CONFIDENCE', 'WEAK_COARSE']


def export_dataset_splits(df, splits_dir, ensemble_out_dir=None):
    """Export per-category dataset splits from a triaged audit DataFrame.

    Consumes the same DataFrame written to ``ensemble_audit_summary.csv`` and
    materializes, under ``splits_dir``:

      - ``ensemble_split_<category>.txt``   one subject_id per line, for each of
        CLEAN_HIGH_CONFIDENCE / WEAK_COARSE / NOISE_REJECT.
      - ``ensemble_split_<category>.csv``   subject_id + consensus_path + key
        triage metrics (Dice, inter-model Dice, |Δβ0|, entropy, action).
      - ``ensemble_split_train_pool.txt``   CLEAN + WEAK (everything kept for the
        Phase-2 training pool; NOISE_REJECT is excluded).
      - ``dataset_splits.json``             machine-readable manifest with the
        active thresholds, per-category counts, and subject lists.

    Only rows with ``status == 'SUCCESS'`` and a recognized ``triage_category``
    are exported. Returns the manifest dict.
    """
    os.makedirs(splits_dir, exist_ok=True)

    if 'status' in df.columns:
        valid = df[df['status'] == 'SUCCESS'].copy()
    else:
        valid = df.copy()

    metric_cols = [c for c in (
        'mean_consensus_dice', 'mean_inter_model_dice',
        'max_betti_diff', 'mean_uncertainty', 'action'
    ) if c in valid.columns]

    manifest = {
        'thresholds': {
            'NOISE_BETTI_DIFF_MAX':  NOISE_BETTI_DIFF_MAX,
            'NOISE_DICE_MIN':        NOISE_DICE_MIN,
            'NOISE_UNCERTAINTY_MAX': NOISE_UNCERTAINTY_MAX,
            'CLEAN_DICE_MIN':        CLEAN_DICE_MIN,
            'CLEAN_INTER_MODEL_MIN': CLEAN_INTER_MODEL_MIN,
            'CLEAN_BETTI_DIFF_MAX':  CLEAN_BETTI_DIFF_MAX,
        },
        'total_success': int(len(valid)),
        'splits': {},
        'train_pool': {},
    }

    if 'triage_category' not in valid.columns:
        print("Warning: no 'triage_category' column found; skipping split export.")
        manifest_path = os.path.join(splits_dir, "dataset_splits.json")
        with open(manifest_path, 'w') as fh:
            json.dump(manifest, fh, indent=2)
        return manifest

    for category, stem in SPLIT_STEMS.items():
        subset = valid[valid['triage_category'] == category].copy()
        if 'subject_id' in subset.columns:
            subset = subset.sort_values('subject_id')
        subject_ids = [str(s) for s in subset.get('subject_id', pd.Series(dtype=str)).tolist()]

        # Plain-text subject list (one id per line)
        txt_path = os.path.join(splits_dir, f"ensemble_split_{stem}.txt")
        with open(txt_path, 'w') as fh:
            fh.write("\n".join(subject_ids))
            if subject_ids:
                fh.write("\n")

        # Rich CSV with consensus path + key metrics for downstream training
        cols = ['subject_id'] + metric_cols
        cols = [c for c in cols if c in subset.columns]
        split_df = subset[cols].copy() if cols else pd.DataFrame({'subject_id': subject_ids})
        if ensemble_out_dir is not None:
            split_df['consensus_path'] = [
                os.path.join(ensemble_out_dir, f"{sid}_consensus.nii.gz") for sid in split_df['subject_id'].astype(str)
            ]
        csv_path = os.path.join(splits_dir, f"ensemble_split_{stem}.csv")
        split_df.to_csv(csv_path, index=False)

        manifest['splits'][category] = {
            'count': int(len(subject_ids)),
            'txt': os.path.abspath(txt_path),
            'csv': os.path.abspath(csv_path),
            'subject_ids': subject_ids,
        }

    # Combined training pool (CLEAN + WEAK), NOISE_REJECT discarded
    pool = valid[valid['triage_category'].isin(TRAIN_POOL_CATEGORIES)].copy()
    if 'subject_id' in pool.columns:
        pool = pool.sort_values('subject_id')
    pool_ids = [str(s) for s in pool.get('subject_id', pd.Series(dtype=str)).tolist()]
    pool_txt = os.path.join(splits_dir, "ensemble_split_train_pool.txt")
    with open(pool_txt, 'w') as fh:
        fh.write("\n".join(pool_ids))
        if pool_ids:
            fh.write("\n")
    manifest['train_pool'] = {
        'categories': TRAIN_POOL_CATEGORIES,
        'count': int(len(pool_ids)),
        'txt': os.path.abspath(pool_txt),
    }

    manifest_path = os.path.join(splits_dir, "dataset_splits.json")
    with open(manifest_path, 'w') as fh:
        json.dump(manifest, fh, indent=2)

    print(f"\n[DATASET SPLITS] Exported to: {splits_dir}")
    for category in SPLIT_STEMS:
        n = manifest['splits'].get(category, {}).get('count', 0)
        print(f"  - {category:<22}: {n:,} subjects -> ensemble_split_{SPLIT_STEMS[category]}.txt/.csv")
    print(f"  - TRAIN_POOL (CLEAN+WEAK) : {manifest['train_pool'].get('count', 0):,} subjects -> ensemble_split_train_pool.txt")
    print(f"  - Manifest                : {manifest_path}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Multi-Model Ensemble Consensus & Automated Data Cleansing")
    parser.add_argument("--pred_dirs", type=str, nargs="+", required=True,
                        help="List of output directories for each model")
    parser.add_argument("--model_names", type=str, nargs="+", default=None,
                        help="Names corresponding to model directories")
    parser.add_argument("--out_dir", type=str, default="./results/ensemble_out",
                        help="Output directory for consensus masks and uncertainty maps")
    parser.add_argument("--out_csv", type=str, default="./results/ensemble_audit_summary.csv",
                        help="Output path for evaluation CSV summary")
    parser.add_argument("--splits_dir", type=str, default=None,
                        help="Directory for exported dataset splits (default: <out_csv dir>/dataset_splits)")
    parser.add_argument("--num_workers", type=int, default=16,
                        help="Number of parallel CPU worker processes (default: 16)")
    parser.add_argument("--num_chunks", type=int, default=1,
                        help="Total number of parallel array chunks (default: 1)")
    parser.add_argument("--chunk_idx", type=int, default=0,
                        help="Index of current array chunk (0-indexed)")
    args = parser.parse_args()

    pred_dirs = args.pred_dirs
    model_names = args.model_names if args.model_names else [f"model_{i+1}" for i in range(len(pred_dirs))]

    if len(pred_dirs) != len(model_names):
        print("ERROR: --pred_dirs and --model_names must have the same number of elements.")
        sys.exit(1)

    print(f"Ensembling {len(pred_dirs)} models across {args.num_workers} parallel workers:")
    for name, pdir in zip(model_names, pred_dirs):
        print(f"  - {name}: {pdir}")

    # Discover common subjects across all model dirs (supports both _gi_seg and _gi_mask filenames)
    subject_maps = {}
    for name, pdir in zip(model_names, pred_dirs):
        files = glob.glob(os.path.join(pdir, "*_gi_seg.nii.gz"))
        if not files:
            files = glob.glob(os.path.join(pdir, "*_gi_mask.nii.gz"))
        if not files:
            # General fallback for any .nii.gz files if neither pattern matches directly
            files = glob.glob(os.path.join(pdir, "*.nii.gz"))
        smap = {}
        for f in files:
            fname = os.path.basename(f)
            sub_id = fname.replace('_gi_seg.nii.gz', '').replace('_gi_mask.nii.gz', '').replace('.nii.gz', '')
            smap[sub_id] = f
        subject_maps[name] = smap

    common_subjects = sorted(list(set.intersection(*[set(m.keys()) for m in subject_maps.values()])))
    print(f"\nFound {len(common_subjects)} total common subjects across all {len(pred_dirs)} models.")

    if not common_subjects:
        print("ERROR: No common subjects found across prediction directories. Check directory contents.")
        sys.exit(1)

    # 1. Deterministic Sharded Chunk Division
    if args.num_chunks > 1:
        chunk_subjects = [sub for i, sub in enumerate(common_subjects) if i % args.num_chunks == args.chunk_idx]
        print(f"GPU Worker [{args.chunk_idx}/{args.num_chunks}]: Assigned {len(chunk_subjects)} / {len(common_subjects)} total scans.")
        common_subjects = chunk_subjects

    # 2. Cryptographically Bound Resume Logic for this Worker's Partition
    results = []
    already_processed = set()
    if os.path.exists(args.out_csv):
        try:
            existing_df = pd.read_csv(args.out_csv)
            if 'subject_id' in existing_df.columns and 'status' in existing_df.columns:
                valid_rows = existing_df[existing_df['status'] == 'SUCCESS']
                for _, row in valid_rows.iterrows():
                    sub = str(row['subject_id'])
                    c_path = os.path.join(args.out_dir, f"{sub}_consensus.nii.gz")
                    u_path = os.path.join(args.out_dir, f"{sub}_uncertainty.nii.gz")
                    if sub not in common_subjects:
                        continue
                    if not (os.path.exists(c_path) and os.path.exists(u_path)):
                        continue
                    if os.path.getsize(c_path) == 0 or os.path.getsize(u_path) == 0:
                        continue

                    mfiles = [subject_maps[name][sub] for name in model_names]
                    expected_fp = compute_input_fingerprint(sub, mfiles, model_names=model_names)
                    if 'input_fingerprint' not in row or pd.isna(row['input_fingerprint']):
                        continue
                    if str(row['input_fingerprint']) != expected_fp:
                        continue
                    if 'consensus_sha256' not in row or pd.isna(row['consensus_sha256']):
                        continue
                    with open(c_path, 'rb') as f_c:
                        curr_sha = hashlib.sha256(f_c.read()).hexdigest()
                    if curr_sha != str(row['consensus_sha256']):
                        continue
                    if 'uncertainty_sha256' not in row or pd.isna(row['uncertainty_sha256']):
                        continue
                    with open(u_path, 'rb') as f_u:
                        curr_u_sha = hashlib.sha256(f_u.read()).hexdigest()
                    if curr_u_sha != str(row['uncertainty_sha256']):
                        continue

                    already_processed.add(sub)
                    results.append(row.to_dict())
                print(f"Loaded {len(already_processed):,} cryptographically verified completed records from {args.out_csv}.")
        except Exception as e:
            print(f"Warning: Could not read existing CSV for resume: {e}")

    # Collect subjects assigned to this worker that still need evaluation
    subjects_to_process = [sub for sub in common_subjects if sub not in already_processed]
    print(f"Skipping {len(already_processed):,} already-audited subjects (found in {args.out_csv}).")
    print(f"Processing {len(subjects_to_process):,} remaining subjects for worker [{args.chunk_idx}/{args.num_chunks}] (out of {len(common_subjects)} assigned).")
    common_subjects = subjects_to_process

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing Deep Ensemble Audit on Device: {device} (Remaining Subjects: {len(common_subjects)})", flush=True)

    total = len(common_subjects)

    if device.type == "cuda":
        # GPU execution: Run in main process to keep CUDA tensors on GPU VRAM
        for completed, sub_id in enumerate(common_subjects, 1):
            mfiles = [subject_maps[name][sub_id] for name in model_names]
            try:
                res = evaluate_subject(sub_id, mfiles, model_names, args.out_dir)
                results.append(res)
                print(f"[{completed}/{total}] GPU Evaluated subject {sub_id} (triage: {res.get('triage_category', 'UNKNOWN')})", flush=True)
            except Exception as e:
                print(f"  [ERROR] Subject {sub_id} failed: {e}", flush=True)

            if completed % 5 == 0 or completed == total:
                print(f"[{completed}/{total}] GPU Progress: {completed/total*100:.1f}% complete", flush=True)
                if results:
                    pd.DataFrame(results).to_csv(args.out_csv, index=False)
    else:
        # CPU execution: If num_workers <= 1, run sequentially to completely avoid
        # any IPC/multiprocessing fork/futex contention.
        if args.num_workers <= 1:
            completed = 0
            for sub_id in common_subjects:
                completed += 1
                mfiles = [subject_maps[name][sub_id] for name in model_names]
                try:
                    res = evaluate_subject(sub_id, mfiles, model_names, args.out_dir)
                    results.append(res)
                    print(f"[{completed}/{total}] CPU Evaluated subject {sub_id} (triage: {res.get('triage_category', 'UNKNOWN')})", flush=True)
                except Exception as e:
                    print(f"  [ERROR] Subject {sub_id} failed: {e}", flush=True)
                    results.append({'subject_id': sub_id, 'status': f'ERROR: {str(e)}'})

                if completed % 5 == 0 or completed == total:
                    print(f"[{completed}/{total}] CPU Progress: {completed/total*100:.1f}% complete", flush=True)
                    if results:
                        pd.DataFrame(results).to_csv(args.out_csv, index=False)
        else:
            import multiprocessing as mp
            tasks = [(sub_id, [subject_maps[name][sub_id] for name in model_names], model_names, args.out_dir) for sub_id in common_subjects]
            start_method = "fork" if hasattr(os, "fork") else "spawn"
            ctx = mp.get_context(start_method)
            with ctx.Pool(processes=args.num_workers) as pool:
                completed = 0
                for res in pool.imap_unordered(_eval_subject_wrapper, tasks, chunksize=1):
                    completed += 1
                    results.append(res)
                    if res.get('status') != 'SUCCESS':
                        print(f"  [ERROR] Subject {res.get('subject_id')} failed: {res.get('status')}", flush=True)
                    if completed % 10 == 0 or completed == total:
                        print(f"[{completed}/{total}] CPU Progress: {completed/total*100:.1f}% complete", flush=True)
                        if results:
                            pd.DataFrame(results).to_csv(args.out_csv, index=False)

    # Build final DataFrame and save final CSV
    df = pd.DataFrame(results)
    csv_dir = os.path.dirname(args.out_csv)
    if csv_dir:
        os.makedirs(csv_dir, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"\nFinal CSV saved: {args.out_csv} ({len(df):,} rows)", flush=True)

    # Print Summary Report
    print("\n" + "=" * 70)
    print("      MULTI-MODEL DEEP ENSEMBLE & AUTOMATED DATA CLEANSING REPORT      ")
    print("=" * 70)
    valid_df = df[df['status'] == 'SUCCESS'] if 'status' in df.columns else pd.DataFrame()
    total_valid = len(valid_df)

    if total_valid > 0:
        n_clean = (valid_df['triage_category'] == 'CLEAN_HIGH_CONFIDENCE').sum()
        n_weak = (valid_df['triage_category'] == 'WEAK_COARSE').sum()
        n_reject = (valid_df['triage_category'] == 'NOISE_REJECT').sum()

        print(f"Total Evaluated Subjects   : {total_valid}")
        print(f"Mean Consensus Dice         : {valid_df['mean_consensus_dice'].mean():.4f}")
        print(f"Mean Inter-Model Dice       : {valid_df['mean_inter_model_dice'].mean():.4f}")
        print(f"Mean Consensus IoU          : {valid_df['mean_consensus_iou'].mean():.4f}")
        print(f"Mean Predictive Entropy     : {valid_df['mean_uncertainty'].mean():.4f}")
        print("-" * 70)
        print("[AUTOMATED DATA CLEANSING BREAKDOWN]")
        print(f"  1. Clean High-Confidence (GKD Distillation + VAE)     : {n_clean} cases ({n_clean/total_valid*100:.1f}%)")
        print(f"  2. Weak / Coarse (Hard Threshold Ignore Class)         : {n_weak} cases ({n_weak/total_valid*100:.1f}%)")
        print(f"  3. Noise Reject (Auto-Excluded from Training Pool)     : {n_reject} cases ({n_reject/total_valid*100:.1f}%)")
    print("=" * 70)
    print(f"Report saved to: {args.out_csv}\n")

    # Export dataset splits (skip for sharded chunk runs; merge_ensemble_chunks.py
    # rebuilds the full CSV first, then splits can be exported from the merged file).
    if args.num_chunks > 1:
        print("[DATASET SPLITS] Skipped for sharded chunk run. "
              "Merge chunks first, then export splits from the merged CSV.")
    elif total_valid > 0:
        splits_dir = args.splits_dir
        if not splits_dir:
            base = os.path.dirname(args.out_csv) or "."
            splits_dir = os.path.join(base, "dataset_splits")
        export_dataset_splits(df, splits_dir, ensemble_out_dir=args.out_dir)

    # Fail closed on failed or incomplete evaluations
    if len(df) == 0:
        print("\n[CRITICAL ERROR] No cases evaluated. Failing closed with exit code 1.", flush=True)
        sys.exit(1)
    if total_valid < len(df):
        n_err = len(df) - total_valid
        print(f"\n[CRITICAL ERROR] Ensemble run completed with {n_err} failures out of {len(df)} total cases ({total_valid} valid). Failing closed with exit code 1.", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
