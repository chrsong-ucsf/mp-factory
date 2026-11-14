#!/usr/bin/env python3
"""
code/utilities/recompute_ensemble_betti_and_triage.py
=====================================================
Recalculates Betti-0 topological component counts with 26-connectivity and
min_component_size=20 filtering across all 8 chunk CSVs and re-triages cases.

Uses already-generated consensus and model prediction NIfTI masks on disk.
Parallelized with multiprocessing across CPU cores.
"""

import os
import sys
import glob
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib

# Setup import path for evaluate_multi_model_ensemble
BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(BASE_DIR / "code" / "evaluation") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "code" / "evaluation"))

from code.evaluation.evaluate_multi_model_ensemble import (
    compute_betti_0,
    triage_case,
    ORGAN_MAP,
)


def process_subject(row_dict, consensus_dir, mednext_dir, swin_dir, min_size=20):
    """Recalculates Betti-0 and triage for a single subject row."""
    subject_id = row_dict["subject_id"]
    cons_path = os.path.join(consensus_dir, f"{subject_id}_consensus.nii.gz")
    mednext_path = os.path.join(mednext_dir, f"{subject_id}_gi_seg.nii.gz")
    swin_path = os.path.join(swin_dir, f"{subject_id}_gi_seg.nii.gz")

    if not (os.path.exists(cons_path) and os.path.exists(mednext_path) and os.path.exists(swin_path)):
        return row_dict

    try:
        cons_data = np.asarray(nib.load(cons_path).get_fdata(), dtype=np.uint8).squeeze()
        mednext_data = np.asarray(nib.load(mednext_path).get_fdata(), dtype=np.uint8).squeeze()
        swin_data = np.asarray(nib.load(swin_path).get_fdata(), dtype=np.uint8).squeeze()

        max_betti_diff = 0
        total_fg_components = 0

        for organ_id, organ_name in ORGAN_MAP.items():
            cons_o = (cons_data == organ_id)
            m_o = (mednext_data == organ_id)
            s_o = (swin_data == organ_id)

            b_cons = compute_betti_0(cons_o, min_size=min_size)
            b_mednext = compute_betti_0(m_o, min_size=min_size)
            b_swin = compute_betti_0(s_o, min_size=min_size)

            diff_m = abs(b_cons - b_mednext)
            diff_s = abs(b_cons - b_swin)
            organ_max_diff = max(diff_m, diff_s)

            row_dict[f"{organ_name}_betti_consensus"] = b_cons
            row_dict[f"{organ_name}_betti_diff_MedNeXt"] = diff_m
            row_dict[f"{organ_name}_betti_diff_Swin-UNETR"] = diff_s
            row_dict[f"{organ_name}_max_betti_diff"] = organ_max_diff

            if organ_max_diff > max_betti_diff:
                max_betti_diff = organ_max_diff

            total_fg_components += b_cons

        row_dict["max_betti_diff"] = max_betti_diff
        row_dict["total_foreground_components"] = total_fg_components

        # Re-evaluate strict triage
        triage_cat, triage_act = triage_case(
            mean_consensus_dice=row_dict["mean_consensus_dice"],
            mean_inter_model_dice=row_dict["mean_inter_model_dice"],
            max_betti_diff=max_betti_diff,
            mean_uncertainty=row_dict["mean_uncertainty"],
            total_foreground_voxels=row_dict.get("total_foreground_voxels"),
            total_foreground_components=total_fg_components,
        )
        row_dict["triage_category"] = triage_cat
        row_dict["action"] = triage_act

    except Exception as e:
        print(f"Error processing {subject_id}: {e}")

    return row_dict


def process_chunk(csv_path, consensus_dir, mednext_dir, swin_dir, min_size=20, max_workers=16):
    df = pd.read_csv(csv_path)
    records = df.to_dict("records")

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(process_subject, r, consensus_dir, mednext_dir, swin_dir, min_size)
            for r in records
        ]
        updated_records = [f.result() for f in futures]

    out_df = pd.DataFrame(updated_records)
    out_df.to_csv(csv_path, index=False)
    print(f"Updated {csv_path}: {len(out_df)} rows. Triage counts: {out_df['triage_category'].value_counts().to_dict()}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pattern", type=str, default="results/ensemble_audit_summary_[0-7].csv")
    parser.add_argument("--consensus_dir", type=str, default="results/ensemble_out")
    parser.add_argument("--mednext_dir", type=str, default="results/mednext_predictions")
    parser.add_argument("--swin_dir", type=str, default="results/swin_unetr_predictions")
    parser.add_argument("--min_size", type=int, default=20)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    csv_files = sorted(glob.glob(args.pattern))
    print(f"Found {len(csv_files)} chunk CSVs matching pattern '{args.pattern}'")
    for csv_file in csv_files:
        process_chunk(csv_file, args.consensus_dir, args.mednext_dir, args.swin_dir, args.min_size, args.workers)


if __name__ == "__main__":
    main()
