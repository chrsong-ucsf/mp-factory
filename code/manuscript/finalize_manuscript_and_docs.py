#!/usr/bin/env python3
"""
code/manuscript/finalize_manuscript_and_docs.py
===============================================
Synchronizes Master Publication Tables, computes SHA-256 verification manifests
for checkpoints and evaluation reports, optionally updates docs/SHOWCASE.md Part III,
and emits docs/POST_REMEDIATION_VERIFICATION_SUMMARY.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def collect_artifact_records(base_dir: Path) -> Dict[str, Any]:
    """Inventory key model checkpoints and evaluation tables with SHA-256 hashes."""
    checkpoint_paths = [
        "results/mednext_models/fold_0/best_mednext_gi.pt",
        "results/mednext_models/fold_1/best_mednext_gi.pt",
        "results/mednext_models/fold_2/best_mednext_gi.pt",
        "results/mednext_models/fold_3/best_mednext_gi.pt",
        "results/swin_unetr_models/fold_0/best_swin_unetr_gi.pt",
        "results/swin_unetr_models/fold_1/best_swin_unetr_gi.pt",
        "results/swin_unetr_models/fold_2/best_swin_unetr_gi.pt",
        "results/swin_unetr_models/fold_3/best_swin_unetr_gi.pt",
        "results/mednext_phase2/fold_0/best_mednext_phase2.pt",
        "results/mednext_phase2/fold_1/best_mednext_phase2.pt",
        "results/mednext_phase2/fold_2/best_mednext_phase2.pt",
        "results/mednext_phase2/fold_3/best_mednext_phase2.pt",
        "results/swin_unetr_phase2/fold_0/best_swin_unetr_phase2.pt",
        "results/swin_unetr_phase2/fold_1/best_swin_unetr_phase2.pt",
        "results/swin_unetr_phase2/fold_2/best_swin_unetr_phase2.pt",
        "results/swin_unetr_phase2/fold_3/best_swin_unetr_phase2.pt",
        "results/project10/checkpoints/stage1_ae_ablation/best_stage1_ae.pt",
        "results/project10/checkpoints/stage2_synthesis_v2/best_synthesis_net.pt",
        "results/project10/checkpoints/stage2_synthesis/best_synthesis_net.pt",
    ]
    if ae_checkpoint := os.environ.get("AE_CKPT"):
        ae_path = base_dir / ae_checkpoint
        recorded_path = os.path.relpath(ae_path, base_dir)
        if recorded_path not in checkpoint_paths:
            checkpoint_paths.append(recorded_path)

    evaluation_paths = [
        "results/ensemble_audit_summary.csv",
        "results/ensemble_phase2_audit_summary.csv",
        "results/model_comparison_phase2.csv",
        "results/jhu_cohort_ct_availability.json",
        "results/jhu_radiologist_master_comparison.csv",
        "results/evaluation_reports/statistical_significance_report.csv",
        "results/project10/manifests/registration_log.csv",
        "results/project10/evaluation_reports/synthesis_metrics.csv",
        "results/project10/evaluation_reports/clinical_turing_test_summary.csv",
        "results/project10/evaluation_reports/contrast_perturbation_stress_test.csv",
        "results/project10/synthetic_tumors/tumor_manifest_master.csv",
        "results/project10/evaluation_reports/tumor_kinetic_controllability_summary.json",
    ]

    checkpoints: List[Dict[str, Any]] = []
    for rel in checkpoint_paths:
        abs_p = base_dir / rel
        if abs_p.is_file():
            checkpoints.append(
                {
                    "path": rel,
                    "exists": True,
                    "size_bytes": abs_p.stat().st_size,
                    "sha256": sha256_file(abs_p),
                }
            )
        else:
            checkpoints.append({"path": rel, "exists": False, "size_bytes": 0, "sha256": None})

    evaluations: List[Dict[str, Any]] = []
    for rel in evaluation_paths:
        abs_p = base_dir / rel
        rec: Dict[str, Any] = {"path": rel, "exists": abs_p.is_file(), "size_bytes": 0, "sha256": None, "rows": None}
        if abs_p.is_file():
            rec["size_bytes"] = abs_p.stat().st_size
            rec["sha256"] = sha256_file(abs_p)
            if abs_p.suffix == ".csv" and abs_p.stat().st_size > 0:
                try:
                    rec["rows"] = int(len(pd.read_csv(abs_p)))
                except Exception:
                    rec["rows"] = None
        evaluations.append(rec)

    return {"checkpoints": checkpoints, "evaluations": evaluations}


def sync_showcase_tables(showcase_path: Path, tables_md_path: Path) -> bool:
    """Replace Part III master publication tables in docs/SHOWCASE.md with compiled tables."""
    if not showcase_path.is_file() or not tables_md_path.is_file():
        return False

    showcase_text = showcase_path.read_text(encoding="utf-8")
    tables_text = tables_md_path.read_text(encoding="utf-8")

    start_marker = "# PART III: Master Publication Tables (Tables 1–4)"
    end_marker = "## 4. Interactive 3D WebGL Viewers & Asset Downloads"
    if start_marker not in showcase_text or end_marker not in showcase_text:
        return False

    body = tables_text
    header_prefix = "# MultiPhase-GI: Master Publication Tables"
    if body.startswith(header_prefix):
        body = body[len(header_prefix):].lstrip("\n")

    prefix = showcase_text.split(start_marker, 1)[0]
    suffix = end_marker + showcase_text.split(end_marker, 1)[1]
    updated = prefix + start_marker + "\n\n" + body.rstrip() + "\n\n" + suffix
    showcase_path.write_text(updated, encoding="utf-8")
    return True


def write_summary_markdown(manifest: Dict[str, Any], out_md: Path) -> None:
    lines = [
        "# MultiPhase-GI Post-Remediation Verification Summary",
        "",
        f"- **Generated At:** `{manifest['generated_at']}`",
        f"- **Base Directory:** `{manifest['base_dir']}`",
        f"- **Manuscript Tables Compiled:** `{manifest['tables_compiled']}`",
        f"- **SHOWCASE Tables Synchronized:** `{manifest['showcase_synced']}`",
        "",
        "## Checkpoints Inventory",
        "",
        "| Checkpoint | Exists | Size (MB) | SHA-256 (prefix) |",
        "| :--- | :---: | ---: | :--- |",
    ]
    for c in manifest["checkpoints"]:
        sha_disp = f"`{c['sha256'][:16]}...`" if c["sha256"] else "N/A"
        lines.append(
            f"| `{c['path']}` | {'YES' if c['exists'] else 'NO'} | {c['size_bytes'] / (1024*1024):.1f} | {sha_disp} |"
        )

    lines.extend(
        [
            "",
            "## Evaluation Artifacts Inventory",
            "",
            "| Artifact | Exists | Rows | SHA-256 (prefix) |",
            "| :--- | :---: | ---: | :--- |",
        ]
    )
    for ev in manifest["evaluations"]:
        sha_disp = f"`{ev['sha256'][:16]}...`" if ev["sha256"] else "N/A"
        rows_disp = str(ev["rows"]) if ev["rows"] is not None else "-"
        lines.append(f"| `{ev['path']}` | {'YES' if ev['exists'] else 'NO'} | {rows_disp} | {sha_disp} |")

    os.makedirs(out_md.parent, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Compile tables, hash verified release artifacts, and sync docs")
    p.add_argument("--base_dir", type=str, default="/mnt/scratch/user/chrsong/mp-factory")
    p.add_argument("--sync_showcase_tables", action="store_true")
    p.add_argument("--allow_partial_tables", action="store_true")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    base_dir = Path(args.base_dir).resolve()

    from code.manuscript import compile_manuscript_tables as cmt

    orig_base, orig_out = cmt.BASE_DIR, cmt.OUT_DIR
    try:
        cmt.BASE_DIR = str(base_dir)
        cmt.OUT_DIR = str(base_dir / "results" / "manuscript")
        cmt.CSV_MODEL_COMP_PHASE2 = str(base_dir / "results" / "model_comparison_phase2.csv")
        cmt.CSV_MODEL_COMP_POOL = str(base_dir / "results" / "model_comparison_pool873.csv")
        cmt.CSV_MODEL_COMP_PHASE3 = str(base_dir / "results" / "model_comparison_phase3.csv")
        cmt.CSV_JHU_MASTER = str(base_dir / "results" / "jhu_radiologist_master_comparison.csv")
        cmt.CSV_JHU_PHASE3 = str(base_dir / "results" / "jhu_radiologist_phase3_comparison.csv")
        cmt.CSV_JHU_PHASE2 = str(base_dir / "results" / "jhu_radiologist_phase2_comparison.csv")
        cmt.CSV_TURING = str(base_dir / "results" / "project10" / "evaluation_reports" / "clinical_turing_test_summary.csv")
        cmt.CSV_SYNTH_METRICS = str(base_dir / "results" / "project10" / "evaluation_reports" / "synthesis_metrics.csv")
        cmt.CSV_TUMOR_MANIFEST = str(base_dir / "results" / "project10" / "synthetic_tumors" / "tumor_manifest_master.csv")

        tables_ok = True
        try:
            cmt.main([] if args.allow_partial_tables else ["--strict"])
        except SystemExit as exc:
            if exc.code not in (0, None):
                tables_ok = False
                if not args.allow_partial_tables:
                    raise
    finally:
        cmt.BASE_DIR = orig_base
        cmt.OUT_DIR = orig_out

    tables_md_path = base_dir / "results" / "manuscript" / "master_manuscript_tables.md"
    showcase_path = base_dir / "docs" / "SHOWCASE.md"
    showcase_synced = False
    if args.sync_showcase_tables:
        showcase_synced = sync_showcase_tables(showcase_path, tables_md_path)

    records = collect_artifact_records(base_dir)
    manifest = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_dir": str(base_dir),
        "tables_compiled": tables_ok and tables_md_path.is_file(),
        "showcase_synced": showcase_synced,
        **records,
    }

    manifest_out = base_dir / "results" / "manuscript" / "verified_release_manifest.json"
    os.makedirs(manifest_out.parent, exist_ok=True)
    manifest_out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    summary_out = base_dir / "docs" / "POST_REMEDIATION_VERIFICATION_SUMMARY.md"
    write_summary_markdown(manifest, summary_out)

    print(
        f"[Finalize] Release manifest -> {manifest_out} | Summary -> {summary_out} | "
        f"SHOWCASE synced: {showcase_synced}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
