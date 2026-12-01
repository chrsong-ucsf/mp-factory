#!/usr/bin/env python3
"""
code/project10/evaluation/verify_tumor_kinetic_controllability.py
=================================================================
Verifies Project 10 procedural tumor kinetic controllability and spatial boundary containment.

Audits:
  1. Per-subtype population enhancement profiles in tumor_manifest_master.csv
     (NCCT -> Arterial -> Venous deltas and LI-RADS directional signature compliance).
  2. Direct dynamic 3D physics test across all 4 subtypes (HCC, PDAC, Hemangioma, Metastasis)
     via MultiPhaseTumorAugment / apply_kinetics confirming exact 0.0 HU outside-mask bleed.
  3. Spot-check of on-disk generated NIfTI volumes/masks under --tumors_dir for finiteness
     and shape alignment.
  4. Emits JSON + Markdown reports explicitly scoped as procedural kinetic controllability.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import nibabel as nib
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from code.project10.kinetics.multiphase_tumor_kinetics import (
    MultiPhaseTumorAugment,
    SUPPORTED_TUMOR_TYPES,
    apply_kinetics,
)

SCOPE_QUALIFICATION = (
    "PROCEDURAL_LIRADS_KINETIC_CONTROLLABILITY_ONLY "
    "(no external biopsy-proven clinical pathology cohort claimed)"
)


def check_subtype_compliance(sub_df: pd.DataFrame, tumor_type: str) -> pd.Series:
    """Return boolean Series indicating expected LI-RADS directional HU behavior."""
    ncct = pd.to_numeric(sub_df["Ncct_Mean_HU"], errors="coerce")
    art = pd.to_numeric(sub_df["Arterial_Mean_HU"], errors="coerce")
    ven = pd.to_numeric(sub_df["Venous_Mean_HU"], errors="coerce")

    if tumor_type == "hcc":
        return (art > ncct) & (ven < art)
    if tumor_type == "pdac":
        return (art < ncct) & (ven < ncct)
    if tumor_type == "hemangioma":
        return (art > ncct) & (ven > ncct)
    if tumor_type == "metastasis":
        return art > ncct
    raise ValueError(f"Unsupported tumor_type: {tumor_type}")


def run_dynamic_containment_suite(shape: tuple[int, int, int] = (48, 48, 48)) -> Dict[str, Any]:
    """Run 3D physical boundary containment tests for all 4 procedural lesion archetypes."""
    base_ct = np.full(shape, 50.0, dtype=np.float32)
    organ_mask = np.zeros(shape, dtype=bool)
    organ_mask[4:-4, 4:-4, 4:-4] = True

    fixed_geo = np.zeros(shape, dtype=bool)
    fixed_geo[16:32, 16:32, 16:32] = True

    results: Dict[str, Any] = {}
    all_passed = True

    for t_type in SUPPORTED_TUMOR_TYPES:
        aug = MultiPhaseTumorAugment(tumor_type=t_type, size="tiny", organ="liver", seed=42)
        aug.sample_geometry(organ_mask)
        geo = aug.geo_mask if (aug.geo_mask is not None and np.any(aug.geo_mask)) else fixed_geo

        phase_stats: Dict[str, Any] = {}
        for phase in ("ncct", "arterial", "venous"):
            out_vol = apply_kinetics(base_ct, organ_mask, geo, tumor_type=t_type, phase=phase)
            outside = ~(geo & organ_mask)
            bleed = float(np.max(np.abs(out_vol[outside] - base_ct[outside]))) if np.any(outside) else 0.0
            inside_delta = float(np.mean(out_vol[geo] - base_ct[geo])) if np.any(geo) else 0.0
            passed = (bleed == 0.0) and bool(np.all(np.isfinite(out_vol)))
            if phase != "ncct":
                passed = passed and (abs(inside_delta) > 0.5)
            all_passed = all_passed and passed
            phase_stats[phase] = {
                "max_outside_mask_hu_bleed": bleed,
                "mean_inside_hu_delta": round(inside_delta, 3),
                "finite": bool(np.all(np.isfinite(out_vol))),
                "passed": passed,
            }

        results[t_type] = {
            "geo_voxels": int(np.sum(geo)),
            "phases": phase_stats,
        }

    return {"all_passed": all_passed, "subtypes": results}


def audit_manifest_and_volumes(
    manifest_csv: str,
    tumors_dir: str,
    sample_volumes: int = 16,
) -> Dict[str, Any]:
    """Audit tumor_manifest_master.csv metrics and optional NIfTI payloads on disk."""
    if not os.path.isfile(manifest_csv):
        raise FileNotFoundError(f"Tumor manifest CSV not found: {manifest_csv}")

    df = pd.read_csv(manifest_csv)
    required_cols = {
        "Tumor_Type",
        "Tumor_Volume_cc",
        "Ncct_Mean_HU",
        "Arterial_Mean_HU",
        "Venous_Mean_HU",
    }
    missing_cols = sorted(required_cols - set(df.columns))
    if missing_cols:
        raise ValueError(f"Tumor manifest {manifest_csv} missing required columns: {missing_cols}")

    subtype_summary: Dict[str, Any] = {}
    for t_type in SUPPORTED_TUMOR_TYPES:
        sub = df[df["Tumor_Type"] == t_type]
        if len(sub) == 0:
            subtype_summary[t_type] = {"count": 0, "compliance_rate": None}
            continue
        comp = check_subtype_compliance(sub, t_type)
        wash_in = sub["Arterial_Mean_HU"] - sub["Ncct_Mean_HU"]
        wash_out = sub["Venous_Mean_HU"] - sub["Arterial_Mean_HU"]
        subtype_summary[t_type] = {
            "count": int(len(sub)),
            "mean_volume_cc": round(float(sub["Tumor_Volume_cc"].mean()), 3),
            "ncct_mean_hu": round(float(sub["Ncct_Mean_HU"].mean()), 2),
            "arterial_mean_hu": round(float(sub["Arterial_Mean_HU"].mean()), 2),
            "venous_mean_hu": round(float(sub["Venous_Mean_HU"].mean()), 2),
            "mean_wash_in_hu": round(float(wash_in.mean()), 2),
            "mean_wash_out_hu": round(float(wash_out.mean()), 2),
            "lirads_directional_compliance_rate": round(float(comp.mean()), 4),
        }

    spot_checked = 0
    spot_failures: List[Dict[str, str]] = []
    if tumors_dir and os.path.isdir(tumors_dir) and sample_volumes > 0 and "Mask_File" in df.columns:
        sampled = df.head(sample_volumes)
        for _, row in sampled.iterrows():
            mask_name = str(row["Mask_File"]).strip()
            mask_path = os.path.join(tumors_dir, mask_name)
            if not os.path.isfile(mask_path):
                continue
            try:
                m_nii = nib.load(mask_path)
                m_arr = np.asanyarray(m_nii.dataobj)
                if not np.all(np.isfinite(m_arr)) or int(np.count_nonzero(m_arr)) == 0:
                    spot_failures.append({"file": mask_name, "error": "empty_or_nonfinite_mask"})
                    continue
                for ph in ("ncct", "arterial", "venous"):
                    v_name = mask_name.replace("_mask.nii.gz", f"_{ph}.nii.gz")
                    v_path = os.path.join(tumors_dir, v_name)
                    if os.path.isfile(v_path):
                        v_nii = nib.load(v_path)
                        v_arr = np.asanyarray(v_nii.dataobj)
                        if v_nii.shape[:3] != m_nii.shape[:3] or not np.all(np.isfinite(v_arr)):
                            spot_failures.append({"file": v_name, "error": "shape_or_finiteness_mismatch"})
                spot_checked += 1
            except Exception as exc:
                spot_failures.append({"file": mask_name, "error": str(exc)})

    containment = run_dynamic_containment_suite()
    overall_passed = bool(containment["all_passed"]) and (len(spot_failures) == 0)

    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "VERIFIED_CONTROLLABILITY" if overall_passed else "FAILED",
        "scope_qualification": SCOPE_QUALIFICATION,
        "manifest_csv": str(manifest_csv),
        "total_lesions": int(len(df)),
        "subtypes": subtype_summary,
        "physics_containment_checks": containment,
        "volume_spot_check": {
            "checked_masks": spot_checked,
            "failures": spot_failures,
        },
    }


def write_markdown_report(summary: Dict[str, Any], out_md: str) -> None:
    lines = [
        "# Project 10 Procedural Tumor Kinetic Controllability Report",
        "",
        f"- **Timestamp:** `{summary['timestamp']}`",
        f"- **Status:** `{summary['status']}`",
        f"- **Scope Qualification:** {summary['scope_qualification']}",
        f"- **Total Audited Lesions:** `{summary['total_lesions']}`",
        "",
        "## Per-Subtype Enhancement Profiles (Procedural Simulator Summary)",
        "",
        "| Subtype | Count | Mean Vol (cm³) | NCCT (HU) | Arterial (HU) | Venous (HU) | ΔWash-in | ΔWash-out | Signature Compliance |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for t_type, st in summary["subtypes"].items():
        if st["count"] == 0:
            lines.append(f"| `{t_type}` | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A |")
        else:
            lines.append(
                f"| `{t_type}` | {st['count']} | {st['mean_volume_cc']:.2f} | {st['ncct_mean_hu']:.1f} | "
                f"{st['arterial_mean_hu']:.1f} | {st['venous_mean_hu']:.1f} | {st['mean_wash_in_hu']:+.1f} | "
                f"{st['mean_wash_out_hu']:+.1f} | {st['lirads_directional_compliance_rate']*100:.1f}% |"
            )

    lines.extend(
        [
            "",
            "## 3D Physical Boundary Containment Check",
            "",
            f"- **All Subtypes Zero Outside-Mask Bleed (`0.0 HU`):** `{summary['physics_containment_checks']['all_passed']}`",
            f"- **On-Disk NIfTI Spot Check:** `{summary['volume_spot_check']['checked_masks']}` masks checked, "
            f"`{len(summary['volume_spot_check']['failures'])}` failures",
        ]
    )

    os.makedirs(os.path.dirname(os.path.abspath(out_md)), exist_ok=True)
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Verify procedural tumor kinetic controllability and containment")
    p.add_argument(
        "--manifest_csv",
        type=str,
        default="/mnt/scratch/user/chrsong/mp-factory/results/project10/synthetic_tumors/tumor_manifest_master.csv",
    )
    p.add_argument(
        "--tumors_dir",
        type=str,
        default="/mnt/scratch/user/chrsong/mp-factory/results/project10/synthetic_tumors",
    )
    p.add_argument(
        "--out_json",
        type=str,
        default="/mnt/scratch/user/chrsong/mp-factory/results/project10/evaluation_reports/tumor_kinetic_controllability_summary.json",
    )
    p.add_argument(
        "--out_md",
        type=str,
        default="/mnt/scratch/user/chrsong/mp-factory/results/project10/evaluation_reports/tumor_kinetic_controllability_report.md",
    )
    p.add_argument("--sample_volumes", type=int, default=16)
    p.add_argument("--run_plot", action="store_true", help="Also regenerate tumor kinetics summary figures")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    summary = audit_manifest_and_volumes(
        manifest_csv=args.manifest_csv,
        tumors_dir=args.tumors_dir,
        sample_volumes=args.sample_volumes,
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as jf:
        json.dump(summary, jf, indent=2)
    write_markdown_report(summary, args.out_md)

    if args.run_plot:
        from code.project10.evaluation.plot_tumor_kinetics import main as plot_main

        plot_main()

    print(
        f"[Tumor Kinetics Verification] Status={summary['status']} | "
        f"Lesions={summary['total_lesions']} | "
        f"BleedAllZero={summary['physics_containment_checks']['all_passed']} | "
        f"Report={args.out_json}",
        flush=True,
    )
    return 0 if summary["status"] == "VERIFIED_CONTROLLABILITY" else 1


if __name__ == "__main__":
    raise SystemExit(main())
