"""Unit and contract tests for prepared next-steps completion scripts."""

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_compare_models_val_fold_and_totalseg_remap(tmp_path):
    from code.utilities.compare_models import is_validation_subject, main as compare_main

    data_dir = tmp_path / "dbox"
    swin_dir = tmp_path / "swin"
    med_dir = tmp_path / "med"
    ts_dir = tmp_path / "totalseg"
    for d in (data_dir, swin_dir, med_dir, ts_dir):
        d.mkdir(parents=True, exist_ok=True)

    shape = (12, 12, 12)
    affine = np.diag([1.5, 1.5, 1.5, 1.0])

    # Create 8 subjects so both fold==0 and fold!=0 exist deterministically
    subjects = [f"BDMAP_{i:08d}" for i in range(1, 9)]
    fold0_expected = {s for s in subjects if is_validation_subject(s, val_fold=0, num_folds=4, seed=42)}
    assert len(fold0_expected) >= 1 and len(fold0_expected) < len(subjects)

    gt_gi = np.zeros(shape, dtype=np.uint8)
    gt_gi[2:6, 2:6, 2:6] = 1   # stomach
    gt_gi[6:9, 2:6, 2:6] = 3   # small_bowel

    # TotalSeg v2 raw full-body IDs (6=stomach, 18=small_bowel)
    ts_raw = np.zeros(shape, dtype=np.uint8)
    ts_raw[2:6, 2:6, 2:6] = 6
    ts_raw[6:9, 2:6, 2:6] = 18

    for sid in subjects:
        sdir = data_dir / sid
        sdir.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(np.zeros(shape, dtype=np.float32), affine), sdir / "ct.nii.gz")
        nib.save(nib.Nifti1Image(gt_gi, affine), sdir / "gi_mask.nii.gz")
        nib.save(nib.Nifti1Image(gt_gi, affine), swin_dir / f"{sid}_gi_seg.nii.gz")
        nib.save(nib.Nifti1Image(gt_gi, affine), med_dir / f"{sid}_gi_seg.nii.gz")
        nib.save(nib.Nifti1Image(ts_raw, affine), ts_dir / f"{sid}_gi_mask.nii.gz")

    out_csv = tmp_path / "comp.csv"
    argv = [
        "compare_models.py",
        "--data_dir", str(data_dir),
        "--swin_pred_dir", str(swin_dir),
        "--mednext_pred_dir", str(med_dir),
        "--totalseg_pred_dir", str(ts_dir),
        "--val_fold", "0",
        "--num_folds", "4",
        "--seed", "42",
        "--max_subjects", "1",
        "--out_csv", str(out_csv),
    ]
    with patch.object(sys, "argv", argv):
        compare_main()

    df = pd.read_csv(out_csv)
    assert len(df) == 1
    assert df.loc[0, "subject_id"] in fold0_expected
    assert df.loc[0, "totalseg_stomach_dice"] == pytest.approx(1.0)
    assert df.loc[0, "totalseg_small_bowel_dice"] == pytest.approx(1.0)
    assert df.loc[0, "totalseg_mean_dice"] == pytest.approx(1.0)


def test_compile_manuscript_table1_measured_and_table4_qualification(tmp_path, monkeypatch):
    from code.manuscript import compile_manuscript_tables as cmt

    comp_csv = tmp_path / "model_comparison_phase2.csv"
    pd.DataFrame([
        {
            "subject_id": "BDMAP_0001",
            "totalseg_stomach_dice": 0.80,
            "swin_stomach_dice": 0.82,
            "mednext_stomach_dice": 0.85,
            "totalseg_duodenum_dice": 0.60,
            "swin_duodenum_dice": 0.62,
            "mednext_duodenum_dice": 0.65,
            "totalseg_small_bowel_dice": 0.70,
            "swin_small_bowel_dice": 0.72,
            "mednext_small_bowel_dice": 0.75,
            "totalseg_colon_dice": 0.75,
            "swin_colon_dice": 0.77,
            "mednext_colon_dice": 0.80,
            "totalseg_mean_dice": 0.7125,
            "swin_mean_dice": 0.7325,
            "mednext_mean_dice": 0.7625,
            "winner": "MedNeXt",
        },
        {
            "subject_id": "BDMAP_0002",
            "totalseg_stomach_dice": 0.82,
            "swin_stomach_dice": 0.84,
            "mednext_stomach_dice": 0.87,
            "totalseg_duodenum_dice": 0.62,
            "swin_duodenum_dice": 0.64,
            "mednext_duodenum_dice": 0.67,
            "totalseg_small_bowel_dice": 0.72,
            "swin_small_bowel_dice": 0.74,
            "mednext_small_bowel_dice": 0.77,
            "totalseg_colon_dice": 0.77,
            "swin_colon_dice": 0.79,
            "mednext_colon_dice": 0.82,
            "totalseg_mean_dice": 0.7325,
            "swin_mean_dice": 0.7525,
            "mednext_mean_dice": 0.7825,
            "winner": "MedNeXt",
        },
    ]).to_csv(comp_csv, index=False)

    t1_tex, t1_md = cmt.build_table_1(csv_file=str(comp_csv))
    assert "TotalSegmentator v2 (CSV)" in t1_tex
    assert "TotalSegmentator v2 (CSV)" in t1_md
    assert "Held-Out" not in t1_md + t1_tex
    assert "(Lit.)" not in t1_md
    assert "MedNeXt-B (Phase 2)" in t1_md

    tumor_csv = tmp_path / "tumor_manifest_master.csv"
    pd.DataFrame([
        {"Tumor_Type": "hcc", "Tumor_Volume_cc": 10.0, "Ncct_Mean_HU": 75.0, "Arterial_Mean_HU": 185.0, "Venous_Mean_HU": 82.0},
        {"Tumor_Type": "pdac", "Tumor_Volume_cc": 12.0, "Ncct_Mean_HU": 76.0, "Arterial_Mean_HU": 54.0, "Venous_Mean_HU": 58.0},
        {"Tumor_Type": "hemangioma", "Tumor_Volume_cc": 8.0, "Ncct_Mean_HU": 77.0, "Arterial_Mean_HU": 144.0, "Venous_Mean_HU": 141.0},
        {"Tumor_Type": "metastasis", "Tumor_Volume_cc": 14.0, "Ncct_Mean_HU": 75.0, "Arterial_Mean_HU": 87.0, "Venous_Mean_HU": 83.0},
    ]).to_csv(tumor_csv, index=False)
    monkeypatch.setattr(cmt, "CSV_TUMOR_MANIFEST", str(tumor_csv))
    t4_tex, t4_md = cmt.build_table_4()
    assert "Procedural LI-RADS enhancement controllability" in t4_tex
    assert "rather than external biopsy-proven clinical pathology validation" in t4_md


def test_predict_jhu_cohort_discovery_and_manifest(tmp_path):
    from code.prediction.predict_jhu_cohort import JHU_SUBJECT_IDS, discover_jhu_cts, main as jhu_main

    d1 = tmp_path / "dir1"
    d2 = tmp_path / "dir2"
    (d1 / "BDMAP_00394224").mkdir(parents=True)
    (d1 / "BDMAP_00394224" / "ct.nii.gz").write_bytes(b"ct1")
    d2.mkdir(parents=True)
    (d2 / "BDMAP_00242113.nii.gz").write_bytes(b"ct2")

    found, missing = discover_jhu_cts([str(d1), str(d2)])
    assert set(found.keys()) == {"BDMAP_00394224", "BDMAP_00242113"}
    assert len(missing) == len(JHU_SUBJECT_IDS) - 2

    manifest_out = tmp_path / "jhu_avail.json"
    rc = jhu_main([
        "--ct_dirs", str(d1), str(d2),
        "--manifest_out", str(manifest_out),
        "--manifest_only",
    ])
    assert rc == 0
    payload = json.loads(manifest_out.read_text(encoding="utf-8"))
    assert payload["found_count"] == 2
    assert payload["missing_count"] == 9

    with pytest.raises(FileNotFoundError, match="Missing 9/11 JHU raw CTs"):
        jhu_main([
            "--ct_dirs", str(d1), str(d2),
            "--manifest_out", str(manifest_out),
            "--require_all_11",
            "--manifest_only",
        ])


def test_p10_stage2_latent_scale_and_sampler_filtering(tmp_path):
    from code.project10.training import train_stage2_synthesis as s2
    from code.project10.evaluation.sample_multiphase_diffusion import (
        DDIMSampler,
        filter_registered_files,
    )

    m = torch.nn.Linear(2, 2)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=5)
    payload = s2.stage2_checkpoint_payload(
        epoch=1,
        model=m,
        optimizer=opt,
        scheduler=sched,
        best_val_loss=0.1,
        ae_checkpoint_sha256="abc",
        conditioning={"totalseg_task": "total", "mask_dir": "/m"},
        timesteps=1000,
        latent_scale_factor=0.625,
    )
    assert payload["latent_scale_factor"] == pytest.approx(0.625)

    pairs_csv = tmp_path / "pairs.csv"
    pd.DataFrame([
        {"pair_id": "CV_A--CV_B", "subject_p0": "CV_A", "subject_target": "CV_B"},
    ]).to_csv(pairs_csv, index=False)

    reg_csv = tmp_path / "reg.csv"
    pd.DataFrame([
        {"pair_id": "CV_A--CV_B", "subject_p0": "CV_A", "subject_target": "CV_B", "status": "PROVISIONAL_PASS_QA_SCREEN", "out_reg_path": "reg/CV_A--CV_B_reg.nii.gz"},
        {"pair_id": "CV_C--CV_D", "subject_p0": "CV_C", "subject_target": "CV_D", "status": "FAILED", "out_reg_path": "reg/CV_C--CV_D_reg.nii.gz"},
    ]).to_csv(reg_csv, index=False)

    candidates = [
        "/tmp/CV_A--CV_B_reg.nii.gz",
        "/tmp/CV_C--CV_D_reg.nii.gz",
        "/tmp/CV_X--CV_Y_reg.nii.gz",
    ]
    kept = filter_registered_files(
        candidates,
        pairs_csv=str(pairs_csv),
        registration_csv=str(reg_csv),
        only_pairs_in_manifest=True,
    )
    assert kept == ["/tmp/CV_A--CV_B_reg.nii.gz"]

    class _DummyZeroEps(torch.nn.Module):
        def forward(self, x, timesteps, source_latent, anatomy_mask, phase_labels=None):
            return torch.zeros_like(x)

    sampler = DDIMSampler(timesteps=10)
    z_out = sampler.sample(
        _DummyZeroEps(),
        source_latent=torch.ones(1, 4, 4, 4, 4),
        anatomy_mask=torch.zeros(1, 5, 4, 4, 4),
        num_inference_steps=2,
        clamp_val=6.0,
    )
    assert z_out.shape == (1, 4, 4, 4, 4)


def test_stress_report_categories_and_turing_merge(tmp_path):
    from code.project10.evaluation.stress_test_contrast_perturbation import (
        PERTURBATION_CONDITIONS,
        generate_markdown_report,
    )
    from code.project10.evaluation.run_clinical_turing_test import merge_turing_chunks

    rows = [
        {
            "pair_id": "P1",
            "condition": cond["name"],
            "category": cond["category"],
            "hu_shift": cond["hu_shift"],
            "noise_sigma": cond["noise_sigma"],
            "mean_retention_dice": 0.90,
            "dice_retention_stomach": 0.91,
            "dice_retention_duodenum": 0.89,
            "dice_retention_small_bowel": 0.90,
            "dice_retention_colon": 0.90,
        }
        for cond in PERTURBATION_CONDITIONS
    ]
    md_path = tmp_path / "stress.md"
    generate_markdown_report(pd.DataFrame(rows), str(md_path))
    md_text = md_path.read_text(encoding="utf-8")
    assert "Systematic HU Shift Consistency" in md_text
    assert "Gaussian Noise Sensitivity" in md_text
    assert "Combined Dual Stress" in md_text

    c0 = tmp_path / "clinical_turing_test_v2_chunk_0.csv"
    c1 = tmp_path / "clinical_turing_test_v2_chunk_1.csv"
    pd.DataFrame([{"pair_id": "B", "mean_turing_dice": 0.8, "passed_turing_test": True}]).to_csv(c0, index=False)
    pd.DataFrame([{"pair_id": "A", "mean_turing_dice": 0.9, "passed_turing_test": True}, {"pair_id": "B", "mean_turing_dice": 0.8, "passed_turing_test": True}]).to_csv(c1, index=False)
    merged_out = tmp_path / "merged_turing.csv"
    merged_df = merge_turing_chunks(str(tmp_path / "clinical_turing_test_v2_chunk_*.csv"), str(merged_out))
    assert list(merged_df["pair_id"]) == ["A", "B"]


def test_turing_merge_requires_expected_shards_and_accepts_empty_worker(tmp_path):
    from code.project10.evaluation.run_clinical_turing_test import merge_turing_chunks

    pattern = str(tmp_path / "chunk_*.csv")
    output = str(tmp_path / "merged.csv")
    pd.DataFrame([{"pair_id": "A"}]).to_csv(tmp_path / "chunk_0.csv", index=False)
    with pytest.raises(FileNotFoundError, match="chunk_1.csv"):
        merge_turing_chunks(pattern, output, expected_shards=2)
    (tmp_path / "chunk_1.csv").touch()
    assert list(merge_turing_chunks(pattern, output, expected_shards=2)["pair_id"]) == ["A"]


def test_verify_tumor_kinetic_controllability_e2e(tmp_path):
    from code.project10.evaluation.verify_tumor_kinetic_controllability import main as kin_main

    tumors_dir = tmp_path / "tumors"
    tumors_dir.mkdir(parents=True)
    shape = (16, 16, 16)
    affine = np.eye(4)
    mask = np.zeros(shape, dtype=np.uint8)
    mask[4:10, 4:10, 4:10] = 1
    vol = np.full(shape, 60.0, dtype=np.float32)

    mask_name = "PAIR1_hcc_mask.nii.gz"
    nib.save(nib.Nifti1Image(mask, affine), tumors_dir / mask_name)
    for ph in ("ncct", "arterial", "venous"):
        nib.save(nib.Nifti1Image(vol, affine), tumors_dir / f"PAIR1_hcc_{ph}.nii.gz")

    manifest_csv = tumors_dir / "tumor_manifest_master.csv"
    pd.DataFrame([
        {"Pair_ID": "PAIR1", "Subject_ID": "CV_1", "Tumor_Type": "hcc", "Organ": "liver", "Tumor_Voxels": 216, "Tumor_Volume_cc": 1.0, "Mask_File": mask_name, "Ncct_Mean_HU": 70.0, "Arterial_Mean_HU": 180.0, "Venous_Mean_HU": 85.0},
        {"Pair_ID": "PAIR1", "Subject_ID": "CV_1", "Tumor_Type": "pdac", "Organ": "pancreas", "Tumor_Voxels": 216, "Tumor_Volume_cc": 1.0, "Mask_File": "missing.nii.gz", "Ncct_Mean_HU": 75.0, "Arterial_Mean_HU": 50.0, "Venous_Mean_HU": 55.0},
        {"Pair_ID": "PAIR1", "Subject_ID": "CV_1", "Tumor_Type": "hemangioma", "Organ": "liver", "Tumor_Voxels": 216, "Tumor_Volume_cc": 1.0, "Mask_File": "missing2.nii.gz", "Ncct_Mean_HU": 75.0, "Arterial_Mean_HU": 145.0, "Venous_Mean_HU": 140.0},
        {"Pair_ID": "PAIR1", "Subject_ID": "CV_1", "Tumor_Type": "metastasis", "Organ": "liver", "Tumor_Voxels": 216, "Tumor_Volume_cc": 1.0, "Mask_File": "missing3.nii.gz", "Ncct_Mean_HU": 75.0, "Arterial_Mean_HU": 90.0, "Venous_Mean_HU": 82.0},
    ]).to_csv(manifest_csv, index=False)

    out_json = tmp_path / "kin_summary.json"
    out_md = tmp_path / "kin_report.md"
    rc = kin_main([
        "--manifest_csv", str(manifest_csv),
        "--tumors_dir", str(tumors_dir),
        "--out_json", str(out_json),
        "--out_md", str(out_md),
        "--sample_volumes", "4",
    ])
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["status"] == "VERIFIED_CONTROLLABILITY"
    assert payload["physics_containment_checks"]["all_passed"] is True
    assert payload["volume_spot_check"]["checked_masks"] == 1
    assert payload["volume_spot_check"]["failures"] == []


def test_finalize_manuscript_and_master_launcher_dry_run(tmp_path):
    from code.manuscript.finalize_manuscript_and_docs import main as finalize_main

    (tmp_path / "results" / "project10" / "evaluation_reports").mkdir(parents=True)
    (tmp_path / "results" / "project10" / "synthetic_tumors").mkdir(parents=True)
    (tmp_path / "docs").mkdir(parents=True)

    pd.DataFrame([{
        "subject_id": "BDMAP_1",
        "totalseg_stomach_dice": 0.8, "swin_stomach_dice": 0.8, "mednext_stomach_dice": 0.85,
        "totalseg_duodenum_dice": 0.6, "swin_duodenum_dice": 0.6, "mednext_duodenum_dice": 0.65,
        "totalseg_small_bowel_dice": 0.7, "swin_small_bowel_dice": 0.7, "mednext_small_bowel_dice": 0.75,
        "totalseg_colon_dice": 0.75, "swin_colon_dice": 0.75, "mednext_colon_dice": 0.8,
        "totalseg_mean_dice": 0.71, "swin_mean_dice": 0.71, "mednext_mean_dice": 0.76,
    }] * 2).to_csv(tmp_path / "results" / "model_comparison_phase2.csv", index=False)
    pd.DataFrame([
        {"model_name": "MedNeXt_Phase2", "subject_id": "BDMAP_00394224", "stomach_dice": 0.8, "duodenum_dice": 0.7, "small_bowel_dice": 0.75, "colon_dice": 0.8, "mean_dice": 0.76, "mean_hd95": 12.0}
    ] * 2).to_csv(tmp_path / "results" / "jhu_radiologist_master_comparison.csv", index=False)
    pd.DataFrame([
        {"L1_Error": 120.0, "Body_L1_Error": 110.0, "SSIM": 0.85, "PSNR": 28.0, "Pearson_R": 0.90}
    ]).to_csv(tmp_path / "results" / "project10" / "evaluation_reports" / "synthesis_metrics.csv", index=False)
    pd.DataFrame([
        {"Tumor_Type": "hcc", "Tumor_Volume_cc": 5.0, "Ncct_Mean_HU": 70.0, "Arterial_Mean_HU": 180.0, "Venous_Mean_HU": 85.0},
        {"Tumor_Type": "pdac", "Tumor_Volume_cc": 5.0, "Ncct_Mean_HU": 75.0, "Arterial_Mean_HU": 50.0, "Venous_Mean_HU": 55.0},
        {"Tumor_Type": "hemangioma", "Tumor_Volume_cc": 5.0, "Ncct_Mean_HU": 75.0, "Arterial_Mean_HU": 145.0, "Venous_Mean_HU": 140.0},
        {"Tumor_Type": "metastasis", "Tumor_Volume_cc": 5.0, "Ncct_Mean_HU": 75.0, "Arterial_Mean_HU": 90.0, "Venous_Mean_HU": 82.0},
    ]).to_csv(tmp_path / "results" / "project10" / "synthetic_tumors" / "tumor_manifest_master.csv", index=False)
    (tmp_path / "docs" / "SHOWCASE.md").write_text(
        "# Intro\n\n# PART III: Master Publication Tables (Tables 1–4)\n\nOLD\n\n## 4. Interactive 3D WebGL Viewers & Asset Downloads\n\nEnd\n",
        encoding="utf-8",
    )

    rc = finalize_main(["--base_dir", str(tmp_path), "--sync_showcase_tables"])
    assert rc == 0
    assert (tmp_path / "results" / "manuscript" / "verified_release_manifest.json").is_file()
    assert (tmp_path / "docs" / "POST_REMEDIATION_VERIFICATION_SUMMARY.md").is_file()
    updated_showcase = (tmp_path / "docs" / "SHOWCASE.md").read_text(encoding="utf-8")
    assert "OLD" not in updated_showcase
    assert "MedNeXt-B (Phase 2)" in updated_showcase

    launcher = REPO_ROOT / "code" / "slurm_scripts" / "submit_next_steps_pipeline.sh"
    proc = subprocess.run(
        ["bash", str(launcher), "--dry-run", "--after_p9_pred", "111", "--after_p10_reg", "222"],
        capture_output=True,
        text=True,
        check=True,
    )
    combined = proc.stdout + proc.stderr
    for expected in (
        "run_compare_models_phase2.sbatch",
        "run_jhu_full_n11_pipeline.sbatch",
        "run_p10_stage2_synth.sbatch",
        "run_p10_sample_multiphase.sbatch",
        "run_p10_evaluate_synthesis.sbatch",
        "run_p10_evaluate_synthesis_merge.sbatch",
        "run_p10_clinical_turing_test_array.sbatch",
        "run_p10_clinical_turing_merge.sbatch",
        "run_contrast_perturbation_stress_test.sbatch",
        "run_verify_tumor_kinetics.sbatch",
        "run_finalize_project.sbatch",
    ):
        assert expected in combined, f"Missing expected stage script {expected} in dry-run output"
