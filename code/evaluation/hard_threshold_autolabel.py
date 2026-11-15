"""
hard_threshold_autolabel.py

Hard-Threshold Auto-Labeling: compares human coarse annotations with ensemble
consensus pseudo-ground truth, and assigns an ignore class (255) to conflicting
voxels (where human label != consensus) so downstream training (e.g.
train_mednext_phase2.py) can skip those pixels via ignore_index=255.

Process:
  1. Read WEAK_COARSE subjects from the ensemble audit CSV (or a split txt file).
  2. For each subject:
       a. Load the human coarse label (CancerVerse_dbox/<subid>/gi_mask.nii.gz
          or folder segmentations/).
       b. Load the ensemble consensus pseudo-GT from ensemble_out/<subid>_consensus.nii.gz.
       c. Resample the consensus to the human label's voxel grid using nearest-neighbor.
       d. Identify agreeing foreground voxels (human label > 0, consensus agrees).
       e. For conflicting voxels (human label > 0, consensus disagrees):
          set to IGNORE_INDEX = 255.
       f. Save the autolabel result as <subject_id>_autolabel.nii.gz in out_dir.
  3. Write augmented CSV recording the percentage of output voxels marked as 'ignore'.

Supports a --splits_file txt alternative to reading the audit CSV directly.
For scans lacking a human coarse label, the consensus mask is used as-is.

Organ label convention (same across all mp-factory pipelines):
    0 = Background, 1 = Stomach, 2 = Duodenum, 3 = Small Bowel, 4 = Colon.
IGNORE_INDEX = 255 matches the IGNORE_INDEX in train_mednext_phase2.py.

Note on ignore_index: The task spec mentions -1, but the training code
(train_mednext_phase2.py DiceCEWithIgnoreLoss) and the NIfTI uint8 label
storage both require 255. PyTorch's F.cross_entropy(ignore_index=255) skips
those voxels identically to ignore_index=-1, but 255 fits in uint8 while -1
does not. We use 255 everywhere for end-to-end consistency.

Usage:
  python hard_threshold_autolabel.py \
    --data_dir /mnt/scratch/user/chrsong/mp-factory/CancerVerse_v2 \
    --consensus_dir /mnt/scratch/user/chrsong/mp-factory/results/ensemble_out \
    --audit_csv /mnt/scratch/user/chrsong/mp-factory/results/ensemble_audit_summary.csv \
    --out_dir /mnt/scratch/user/chrsong/mp-factory/results/autolabel_out \
    --num_workers 16
"""

import os
import sys
import glob
import argparse
import gc
import numpy as np
import pandas as pd
import nibabel as nib

_eval_dir = os.path.dirname(os.path.abspath(__file__))
if _eval_dir not in sys.path:
    sys.path.insert(0, _eval_dir)
from schema_mapping import (
    normalize_to_gi_classes,
    resample_label_to_reference,
    GI_IGNORE_INDEX,
)

# NOTE: nibabel (and optionally nilearn) imported lazily inside
# autolabel_subject so this module is importable (for unit tests) even where
# those deps are absent.

# Matches IGNORE_INDEX in train_mednext_phase2.py (DiceCEWithIgnoreLoss).
IGNORE_INDEX = 255

ORGAN_MAP = {
    1: 'stomach',
    2: 'duodenum',
    3: 'small_bowel',
    4: 'colon',
}

ORGAN_KEYWORDS = {
    1: ['stomach'],
    2: ['duodenum'],
    3: ['small_bowel', 'small_intestine', 'intestine', 'smallbowel'],
    4: ['colon', 'rectum'],
}


def resolve_human_label(data_dir, subject_id):
    """Return the primary human label file for a subject, or None.

    Checks, in order:
      1. ``{data_dir}/{subject_dir}/gi_mask.nii.gz``  (single multi-organ mask)
      2. ``{data_dir}/{subject_dir}/segmentations/``   (individual organ files)
    """
    combined = os.path.join(data_dir, subject_id, "gi_mask.nii.gz")
    if os.path.isfile(combined):
        return ("combined", combined)

    seg_dir = os.path.join(data_dir, subject_id, "segmentations")
    if os.path.isdir(seg_dir) and glob.glob(os.path.join(seg_dir, "*.nii.gz")):
        return ("segmentations", seg_dir)

    return (None, None)


def autolabel_subject(subject_id, data_dir, consensus_dir, out_dir, overwrite=False):
    """Process a single WEAK_COARSE subject -> *_autolabel.nii.gz + stats dict."""
    import nibabel as nib
    import nibabel.processing as nip

    result = {'subject_id': subject_id, 'status': 'PROCESSING'}
    try:
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"{subject_id}_autolabel.nii.gz")
        if os.path.isfile(out_path) and os.path.getsize(out_path) > 0 and not overwrite:
            result.update({
                'status': 'SUCCESS',
                'output_path': out_path,
                'cached': True,
            })
            return result

        label_kind, label_path = resolve_human_label(data_dir, subject_id)
        if label_kind is None:
            result['status'] = 'SKIP: no human coarse label found'
            return result

        consensus_path = os.path.join(consensus_dir, f"{subject_id}_consensus.nii.gz")
        if not os.path.isfile(consensus_path):
            result['status'] = 'SKIP: no consensus mask'
            return result

        # ---- load human label(s) ----
        if label_kind == "combined":
            human_nii = nib.load(label_path)
            human_arr = np.asanyarray(human_nii.dataobj).astype(np.uint8)
        elif label_kind == "segmentations":
            # Merge individual organ NIfTIs, guided by ct.nii.gz for shape/affine.
            ct_path = os.path.join(data_dir, subject_id, "ct.nii.gz")
            ct_nii = nib.load(ct_path)
            ct_arr = np.asanyarray(ct_nii.dataobj).squeeze()
            human_arr = np.zeros_like(ct_arr, dtype=np.uint8)

            seg_dir = label_path
            matched_ids = set()
            for fname in sorted(os.listdir(seg_dir)):
                if not fname.endswith('.nii.gz'):
                    continue
                base = fname.replace('.nii.gz', '').lower()
                seg_nii = nib.load(os.path.join(seg_dir, fname))
                seg_arr = np.asanyarray(seg_nii.dataobj).squeeze().astype(np.uint8)
                # Resample to CT voxel grid with physical coordinate alignment and zero padding (F02/F04)
                if seg_arr.shape != human_arr.shape or not np.allclose(seg_nii.affine, ct_nii.affine, atol=1e-3):
                    seg_arr = resample_label_to_reference(
                        seg_arr, seg_nii.affine, ct_nii.affine, human_arr.shape, order=0, cval=0.0
                    )
                # Match organ id from keywords.
                for oid, kws in ORGAN_KEYWORDS.items():
                    if any(kw in base for kw in kws) and oid not in matched_ids:
                        human_arr[seg_arr > 0] = oid
                        matched_ids.add(oid)
                        break
            human_nii = nib.Nifti1Image(human_arr, ct_nii.affine, ct_nii.header)
        else:
            result['status'] = 'SKIP: unknown label kind'
            return result

        # If it's a combined mask, remap labels using canonical schema mapping
        if label_kind == "combined":
            human_arr = normalize_to_gi_classes(human_arr)

        # Clamp to 0..4 range.
        human_arr = np.where((human_arr >= 1) & (human_arr <= 4), human_arr, 0).astype(np.uint8)
        human_nii = nib.Nifti1Image(human_arr, human_nii.affine, human_nii.header)

        # ---- load consensus, resample to human grid with physical alignment ----
        cons_nii = nib.load(consensus_path)
        cons_arr = np.asanyarray(cons_nii.dataobj).astype(np.uint8)

        if cons_arr.shape != human_arr.shape or not np.allclose(cons_nii.affine, human_nii.affine, atol=1e-3):
            try:
                cons_arr = resample_label_to_reference(
                    cons_arr, cons_nii.affine, human_nii.affine, human_arr.shape
                )
            except Exception as res_err:
                result['status'] = f'SKIP: resampling failed: {res_err}'
                return result

        cons_arr = np.where((cons_arr >= 1) & (cons_arr <= 4), cons_arr, 0).astype(np.uint8)

        # Check for consensus spatial support mask
        supp_path = os.path.join(consensus_dir, f"{subject_id}_consensus_support.nii.gz")
        supp_arr = None
        if os.path.isfile(supp_path):
            try:
                supp_nii = nib.load(supp_path)
                supp_arr = np.asanyarray(supp_nii.dataobj).astype(np.uint8)
                if supp_arr.shape != human_arr.shape or not np.allclose(supp_nii.affine, human_nii.affine, atol=1e-3):
                    supp_arr = resample_label_to_reference(
                        supp_arr, supp_nii.affine, human_nii.affine, human_arr.shape
                    )
            except Exception:
                supp_arr = None

        # ---- hard threshold: conflicting voxels -> IGNORE_INDEX ----
        autolabel = human_arr.copy()
        fg_mask = human_arr > 0
        n_fg = int(fg_mask.sum())

        # conflicting foreground voxels: human has an organ label, consensus does NOT match
        conflict = fg_mask & (human_arr != cons_arr)
        if supp_arr is not None:
            # Only out-of-support FOREGROUND voxels are masked to ignore (background remains 0)
            conflict = conflict | (fg_mask & (supp_arr == 0))

        n_ignore = int(conflict.sum())
        pct_ignore = round((n_ignore / n_fg * 100.0) if n_fg > 0 else 0.0, 2)

        autolabel[conflict] = IGNORE_INDEX

        out_path = os.path.join(out_dir, f"{subject_id}_autolabel.nii.gz")
        out_nii = nib.Nifti1Image(autolabel, human_nii.affine, human_nii.header)
        nib.save(out_nii, out_path)

        result.update({
            'status': 'SUCCESS',
            'n_foreground_voxels': n_fg,
            'n_ignore_voxels': n_ignore,
            'pct_ignore': pct_ignore,
            'output_path': out_path,
        })

    except Exception as exc:
        result['status'] = f'ERROR: {str(exc)}'
    finally:
        gc.collect()

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Hard-Threshold Autolabel: mark conflicting human/consensus voxels as IGNORE_INDEX=255")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="CancerVerse_dbox / human coarse label root")
    parser.add_argument("--consensus_dir", type=str, required=True,
                        help="Ensemble consensus mask directory (ensemble_out)")
    parser.add_argument("--out_dir", type=str, required=True,
                        help="Autolabel NIfTI output directory")
    parser.add_argument("--audit_csv", type=str, default=None,
                        help="Audit CSV (ensemble_audit_summary.csv) — reads WEAK_COARSE subjects")
    parser.add_argument("--splits_file", type=str, default=None,
                        help="Plain text file with one subject_id per line")
    parser.add_argument("--out_csv", type=str, default=None,
                        help="Output stats CSV path (defaults to <out_dir>/autolabel_summary.csv)")
    parser.add_argument("--num_workers", type=int, default=16,
                        help="Number of parallel worker processes (default: 16)")
    parser.add_argument("--overwrite", action="store_true", default=False,
                        help="Overwrite existing autolabel masks")
    args = parser.parse_args()

    # Resolve subject list
    if args.splits_file and os.path.isfile(args.splits_file):
        with open(args.splits_file) as fh:
            subjects = [ln.strip() for ln in fh if ln.strip()]
        print(f"Loaded {len(subjects)} subjects from {args.splits_file}")
    elif args.audit_csv and os.path.isfile(args.audit_csv):
        df = pd.read_csv(args.audit_csv)
        df_weak = df[df['triage_category'] == 'WEAK_COARSE']
        subjects = list(df_weak['subject_id'].astype(str))
        print(f"Loaded {len(subjects)} WEAK_COARSE subjects from {args.audit_csv}")
    else:
        print("ERROR: Provide --audit_csv or --splits_file.")
        sys.exit(1)

    if not subjects:
        print("No subjects to process.")
        return

    os.makedirs(args.out_dir, exist_ok=True)
    out_csv = args.out_csv or os.path.join(args.out_dir, "autolabel_summary.csv")

    print(f"Processing {len(subjects)} subjects with {args.num_workers} workers ...")
    from concurrent.futures import ProcessPoolExecutor, as_completed
    results = []
    if args.num_workers > 1:
        with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
            futures = {
                pool.submit(autolabel_subject, sid, args.data_dir, args.consensus_dir, args.out_dir, args.overwrite): sid
                for sid in subjects
            }
            for completed, fut in enumerate(as_completed(futures), 1):
                res = fut.result()
                results.append(res)
                if completed % 100 == 0 or completed == len(subjects):
                    print(f"  [{completed}/{len(subjects)}] ({completed/len(subjects)*100:.1f}%)", flush=True)
    else:
        for completed, sub_id in enumerate(subjects, 1):
            res = autolabel_subject(sub_id, args.data_dir, args.consensus_dir, args.out_dir, args.overwrite)
            results.append(res)
            if completed % 100 == 0 or completed == len(subjects):
                print(f"  [{completed}/{len(subjects)}] ({completed/len(subjects)*100:.1f}%)", flush=True)

    df_out = pd.DataFrame(results)
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    df_out.to_csv(out_csv, index=False)
    print(f"Stats CSV saved: {out_csv}")

    ok = df_out['status'] == 'SUCCESS'
    n_success = ok.sum()
    print("\n[AUTOLABEL SUMMARY]")
    print(f"Total subjects        : {len(subjects)}")
    print(f"  Success             : {n_success}")
    print(f"  Failed / Skipped    : {len(subjects) - n_success}")
    if n_success > 0 and 'pct_ignore' in df_out.columns:
        valid_pct = df_out.loc[ok, 'pct_ignore'].dropna()
        if not valid_pct.empty:
            print(f"  Mean pct ignore     : {valid_pct.mean():.2f} %")
    print(f"Autolabel output dir  : {args.out_dir}")


if __name__ == "__main__":
    main()