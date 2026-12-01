"""
compare_models.py

Compares MedNeXt vs Swin-UNETR GI segmentation predictions against ground truth
organ labels. Computes per-organ and mean Dice scores for both models on a held-out
subset of subjects that have:
  - Ground truth in BDMAP_*/segmentations/ (stomach, duodenum, small_bowel/intestine, colon)
  - Swin-UNETR prediction: results/swin_unetr_predictions/{subject}_gi_seg.nii.gz
  - MedNeXt prediction: results/mednext_predictions/{subject}_gi_seg.nii.gz

Usage:
  python compare_models.py \
    --data_dir /mnt/scratch/user/chrsong/mp-factory/CancerVerse_dbox \
    --swin_pred_dir /mnt/scratch/user/chrsong/mp-factory/results/swin_unetr_predictions \
    --mednext_pred_dir /mnt/scratch/user/chrsong/mp-factory/results/mednext_predictions \
    --out_csv /mnt/scratch/user/chrsong/mp-factory/results/model_comparison.csv \
    --max_subjects 200
"""

import os
import sys
import glob
import hashlib
import argparse
import csv
import numpy as np
import nibabel as nib

ORGAN_IDS   = [1, 2, 3, 4]
ORGAN_NAMES = {1: 'stomach', 2: 'duodenum', 3: 'small_bowel', 4: 'colon'}
ORGAN_ALIASES = {
    1: ['stomach'],
    2: ['duodenum'],
    3: ['small_bowel', 'intestine', 'small_intestine'],
    4: ['colon'],
}
TOTALSEG_V2_TO_GI = {6: 1, 19: 2, 18: 3, 20: 4}


def is_validation_subject(subject_id: str, val_fold: int, num_folds: int = 4, seed: int = 42) -> bool:
    """Return True iff subject_id hashes to val_fold under the trainer MD5 fold assignment."""
    digest = int(hashlib.md5(f"cv_fold::{seed}::{subject_id}".encode()).hexdigest(), 16)
    return (digest % num_folds) == val_fold


def find_totalseg_mask(totalseg_pred_dir: str, subject_id: str) -> str | None:
    """Locate a TotalSegmentator prediction NIfTI for subject_id."""
    if not totalseg_pred_dir:
        return None
    for candidate in (
        os.path.join(totalseg_pred_dir, f"{subject_id}_gi_mask.nii.gz"),
        os.path.join(totalseg_pred_dir, f"{subject_id}_mask.nii.gz"),
        os.path.join(totalseg_pred_dir, f"{subject_id}.nii.gz"),
    ):
        if os.path.exists(candidate):
            return candidate
    return None


def load_aligned_prediction(pred_path: str, ct_nii, remap_totalseg: bool = False) -> np.ndarray:
    """Load a prediction mask, resample to ct_nii if needed, and optionally remap TotalSeg v2 IDs."""
    import nibabel.processing as nip

    pred_nii = nib.load(pred_path)
    pred_data = np.asanyarray(pred_nii.dataobj).squeeze().astype(np.uint8)
    pred_3d = nib.Nifti1Image(pred_data, pred_nii.affine, pred_nii.header)
    if pred_data.shape != ct_nii.shape or not np.allclose(pred_nii.affine, ct_nii.affine, atol=1e-3):
        pred_res = nip.resample_from_to(pred_3d, ct_nii, order=0)
        pred_arr = np.asanyarray(pred_res.dataobj).astype(np.uint8)
    else:
        pred_arr = pred_data

    if remap_totalseg and pred_arr.size > 0 and int(pred_arr.max()) > 4:
        mapped = np.zeros_like(pred_arr, dtype=np.uint8)
        for src_id, dst_id in TOTALSEG_V2_TO_GI.items():
            mapped[pred_arr == src_id] = dst_id
        pred_arr = mapped

    return pred_arr


def dice_score(pred, gt, organ_id):
    """Compute binary Dice score for a single organ class."""
    p = (pred == organ_id).astype(np.uint8)
    g = (gt   == organ_id).astype(np.uint8)
    intersection = (p * g).sum()
    denom = p.sum() + g.sum()
    if denom == 0:
        return float('nan')   # organ absent in both pred and GT → skip
    return 2.0 * intersection / denom


def load_ground_truth(subject_dir):
    """Merge individual organ segmentation NIfTIs into a single label map aligned to CT geometry."""
    import nibabel.processing as nip

    seg_dir = os.path.join(subject_dir, "segmentations")
    search_dir = seg_dir if os.path.exists(seg_dir) else subject_dir

    ct_path = os.path.join(subject_dir, "ct.nii.gz")
    ct_nii  = nib.load(ct_path)

    # Check for combined mask first
    combined_mask = os.path.join(subject_dir, "gi_mask.nii.gz")
    if os.path.exists(combined_mask):
        comb_nii = nib.load(combined_mask)
        comb_data = np.asanyarray(comb_nii.dataobj).squeeze().astype(np.uint8)
        comb_3d = nib.Nifti1Image(comb_data, comb_nii.affine, comb_nii.header)
        if comb_data.shape != ct_nii.shape or not np.allclose(comb_nii.affine, ct_nii.affine, atol=1e-3):
            comb_res = nip.resample_from_to(comb_3d, ct_nii, order=0)
            return np.asanyarray(comb_res.dataobj).astype(np.uint8), ct_nii
        return comb_data, ct_nii

    gt_arr  = np.zeros(ct_nii.shape, dtype=np.uint8)

    for organ_id, aliases in ORGAN_ALIASES.items():
        for alias in aliases:
            fpath = os.path.join(search_dir, f"{alias}.nii.gz")
            if os.path.exists(fpath):
                o_nii = nib.load(fpath)
                o_data = np.asanyarray(o_nii.dataobj).squeeze().astype(np.uint8)
                o_3d = nib.Nifti1Image(o_data, o_nii.affine, o_nii.header)
                if o_data.shape != ct_nii.shape or not np.allclose(o_nii.affine, ct_nii.affine, atol=1e-3):
                    o_res = nip.resample_from_to(o_3d, ct_nii, order=0)
                    o_arr = np.asanyarray(o_res.dataobj) > 0
                else:
                    o_arr = o_data > 0
                gt_arr[o_arr] = organ_id
                break

    return gt_arr, ct_nii


def main():
    parser = argparse.ArgumentParser(description="Compare MedNeXt vs Swin-UNETR GI segmentation quality")
    parser.add_argument("--data_dir",       type=str,
                        default="/mnt/scratch/user/chrsong/mp-factory/CancerVerse_dbox")
    parser.add_argument("--swin_pred_dir",  type=str,
                        default="/mnt/scratch/user/chrsong/mp-factory/results/swin_unetr_predictions")
    parser.add_argument("--mednext_pred_dir", type=str,
                        default="/mnt/scratch/user/chrsong/mp-factory/results/mednext_predictions")
    parser.add_argument("--out_csv", type=str,
                        default="/mnt/scratch/user/chrsong/mp-factory/results/model_comparison.csv")
    parser.add_argument("--max_subjects", type=int, default=200,
                        help="Max number of subjects to evaluate (default: 200)")
    parser.add_argument("--val_fold", type=int, default=None,
                        help="If set, restrict comparison to held-out subjects hashing to this validation fold")
    parser.add_argument("--num_folds", type=int, default=4,
                        help="Number of CV folds for --val_fold hash filtering (default: 4)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Fold hash seed matching training scripts (default: 42)")
    parser.add_argument("--totalseg_pred_dir", type=str, default=None,
                        help="Optional directory containing TotalSegmentator predictions to score alongside MedNeXt/Swin")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)

    # Collect subjects that have BOTH prediction files
    subject_dirs = sorted([
        os.path.join(args.data_dir, d)
        for d in os.listdir(args.data_dir)
        if os.path.isdir(os.path.join(args.data_dir, d))
    ])

    evaluated = []
    skipped   = 0
    fold_filtered = 0

    print(f"Scanning {len(subject_dirs)} subjects for evaluation...", flush=True)

    for sub_dir in subject_dirs:
        subject_id = os.path.basename(sub_dir)
        if args.val_fold is not None and not is_validation_subject(subject_id, args.val_fold, args.num_folds, args.seed):
            fold_filtered += 1
            continue

        if len(evaluated) >= args.max_subjects:
            break

        ct_path      = os.path.join(sub_dir, "ct.nii.gz")
        swin_path    = os.path.join(args.swin_pred_dir,    f"{subject_id}_gi_seg.nii.gz")
        mednext_path = os.path.join(args.mednext_pred_dir, f"{subject_id}_gi_seg.nii.gz")

        if not all(os.path.exists(p) for p in [ct_path, swin_path, mednext_path]):
            skipped += 1
            continue

        # Check ground truth has at least one organ label or combined mask
        seg_dir    = os.path.join(sub_dir, "segmentations")
        search_dir = seg_dir if os.path.exists(seg_dir) else sub_dir
        has_gt = any(
            any(os.path.exists(os.path.join(search_dir, f"{alias}.nii.gz")) for alias in aliases)
            for aliases in ORGAN_ALIASES.values()
        ) or os.path.exists(os.path.join(sub_dir, "gi_mask.nii.gz"))
        if not has_gt:
            skipped += 1
            continue

        evaluated.append(sub_dir)

    print(
        f"  Evaluating {len(evaluated)} subjects | Skipped (missing files): {skipped}"
        + (f" | Non-val-fold filtered: {fold_filtered} (val_fold={args.val_fold})" if args.val_fold is not None else ""),
        flush=True,
    )

    has_totalseg = bool(args.totalseg_pred_dir)

    # CSV header
    fieldnames = ['subject_id']
    for name in ORGAN_NAMES.values():
        cols = [f'swin_{name}_dice', f'mednext_{name}_dice']
        if has_totalseg:
            cols.append(f'totalseg_{name}_dice')
        fieldnames += cols
    fieldnames += ['swin_mean_dice', 'mednext_mean_dice']
    if has_totalseg:
        fieldnames.append('totalseg_mean_dice')
    fieldnames.append('winner')

    swin_organ_scores     = {oid: [] for oid in ORGAN_IDS}
    mednext_organ_scores  = {oid: [] for oid in ORGAN_IDS}
    totalseg_organ_scores = {oid: [] for oid in ORGAN_IDS}
    swin_wins = mednext_wins = ties = 0

    with open(args.out_csv, 'w', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for idx, sub_dir in enumerate(evaluated, 1):
            subject_id = os.path.basename(sub_dir)
            print(f"  [{idx}/{len(evaluated)}] {subject_id}", flush=True)

            try:
                gt_arr, ct_nii = load_ground_truth(sub_dir)
                swin_arr = load_aligned_prediction(
                    os.path.join(args.swin_pred_dir, f"{subject_id}_gi_seg.nii.gz"),
                    ct_nii,
                    remap_totalseg=False,
                )
                mednext_arr = load_aligned_prediction(
                    os.path.join(args.mednext_pred_dir, f"{subject_id}_gi_seg.nii.gz"),
                    ct_nii,
                    remap_totalseg=False,
                )

                ts_arr = None
                if has_totalseg:
                    ts_path = find_totalseg_mask(args.totalseg_pred_dir, subject_id)
                    if ts_path is not None:
                        ts_arr = load_aligned_prediction(ts_path, ct_nii, remap_totalseg=True)

                row = {'subject_id': subject_id}
                swin_dices     = []
                mednext_dices  = []
                totalseg_dices = []

                for oid in ORGAN_IDS:
                    name = ORGAN_NAMES[oid]
                    sd   = dice_score(swin_arr,    gt_arr, oid)
                    md   = dice_score(mednext_arr, gt_arr, oid)
                    row[f'swin_{name}_dice']    = f"{sd:.4f}" if not np.isnan(sd) else 'N/A'
                    row[f'mednext_{name}_dice'] = f"{md:.4f}" if not np.isnan(md) else 'N/A'

                    if not np.isnan(sd):
                        swin_dices.append(sd)
                        swin_organ_scores[oid].append(sd)
                    if not np.isnan(md):
                        mednext_dices.append(md)
                        mednext_organ_scores[oid].append(md)

                    if has_totalseg:
                        td = dice_score(ts_arr, gt_arr, oid) if ts_arr is not None else float('nan')
                        row[f'totalseg_{name}_dice'] = f"{td:.4f}" if not np.isnan(td) else 'N/A'
                        if not np.isnan(td):
                            totalseg_dices.append(td)
                            totalseg_organ_scores[oid].append(td)

                swin_mean    = np.mean(swin_dices)    if swin_dices    else float('nan')
                mednext_mean = np.mean(mednext_dices) if mednext_dices else float('nan')

                row['swin_mean_dice']    = f"{swin_mean:.4f}"    if not np.isnan(swin_mean)    else 'N/A'
                row['mednext_mean_dice'] = f"{mednext_mean:.4f}" if not np.isnan(mednext_mean) else 'N/A'

                if has_totalseg:
                    ts_mean = np.mean(totalseg_dices) if totalseg_dices else float('nan')
                    row['totalseg_mean_dice'] = f"{ts_mean:.4f}" if not np.isnan(ts_mean) else 'N/A'

                if np.isnan(swin_mean) and np.isnan(mednext_mean):
                    row['winner'] = 'N/A'
                elif np.isnan(swin_mean):
                    row['winner'] = 'MedNeXt'; mednext_wins += 1
                elif np.isnan(mednext_mean):
                    row['winner'] = 'Swin'; swin_wins += 1
                elif mednext_mean > swin_mean + 0.005:
                    row['winner'] = 'MedNeXt'; mednext_wins += 1
                elif swin_mean > mednext_mean + 0.005:
                    row['winner'] = 'Swin'; swin_wins += 1
                else:
                    row['winner'] = 'Tie'; ties += 1

                writer.writerow(row)

            except Exception as e:
                print(f"    [ERROR] {subject_id}: {e}", flush=True)

    # Final summary
    print("\n" + "="*60, flush=True)
    print("          MODEL COMPARISON SUMMARY", flush=True)
    print("="*60, flush=True)
    print(f"  Subjects evaluated: {len(evaluated)}", flush=True)
    print(f"\n  Per-organ Mean Dice across all subjects:", flush=True)
    if has_totalseg:
        print(f"  {'Organ':<20} {'TotalSeg':>12} {'Swin-UNETR':>12} {'MedNeXt':>12}", flush=True)
        print(f"  {'-'*58}", flush=True)
    else:
        print(f"  {'Organ':<20} {'Swin-UNETR':>12} {'MedNeXt':>12}", flush=True)
        print(f"  {'-'*44}", flush=True)
    for oid in ORGAN_IDS:
        name = ORGAN_NAMES[oid]
        s_mean = np.mean(swin_organ_scores[oid])    if swin_organ_scores[oid]    else float('nan')
        m_mean = np.mean(mednext_organ_scores[oid]) if mednext_organ_scores[oid] else float('nan')
        winner_tag = " ✓" if not np.isnan(m_mean) and not np.isnan(s_mean) and m_mean > s_mean else ""
        if has_totalseg:
            t_mean = np.mean(totalseg_organ_scores[oid]) if totalseg_organ_scores[oid] else float('nan')
            print(f"  {name:<20} {t_mean:>12.4f} {s_mean:>12.4f} {m_mean:>12.4f}{winner_tag}", flush=True)
        else:
            print(f"  {name:<20} {s_mean:>12.4f} {m_mean:>12.4f}{winner_tag}", flush=True)

    all_swin    = [d for oid in ORGAN_IDS for d in swin_organ_scores[oid]]
    all_mednext = [d for oid in ORGAN_IDS for d in mednext_organ_scores[oid]]
    print(f"\n  Overall Mean Dice:   Swin-UNETR={np.mean(all_swin):.4f}  MedNeXt={np.mean(all_mednext):.4f}", flush=True)
    print(f"\n  Per-subject wins:    Swin={swin_wins}  MedNeXt={mednext_wins}  Ties={ties}", flush=True)
    overall_winner = "MedNeXt" if np.mean(all_mednext) > np.mean(all_swin) else "Swin-UNETR"
    print(f"\n  *** RECOMMENDED MODEL FOR INFERENCE: {overall_winner} ***", flush=True)
    print(f"\n  Results saved to: {args.out_csv}", flush=True)


if __name__ == "__main__":
    main()
