# QUARANTINE REGISTRY & EVIDENCE WITHDRAWAL DOSSIER

**Registry Version:** `QUARANTINE-v1.1`  
**Last Updated:** `2026-11-17`  
**Committed Location:** [`docs/quarantine_registry.json`](file:///mnt/scratch/user/chrsong/mp-factory/docs/quarantine_registry.json)

## Purpose
This registry documents and tracks historical research outputs, checkpoints, summary metrics, and data archives that have been formally invalidated by forensic code/data audits. Quarantined artifacts are strictly excluded from all manuscript tables, production claims, and downstream pipeline consumption.

---

## Quarantined Artifact Inventory

### 1. `QR-2026-001`: Historical Ensemble Phase 3 Audit Summary
- **Artifact Path:** `results/ensemble_phase3_audit_summary.csv`
- **Verified Exists:** `true` | **SHA-256:** `6a2f3341ba43692028cc631295cf0728ba6db9a0a1a3ac3495f9069643556465`
- **Generating Commit:** `b3ff512` | **Status:** `KNOWN_INVALID`
- **Defect Classification:** `FALSE_BACKGROUND_SUPERVISION_AND_AFFINE_MISMATCH`
- **Invalidation Evidence:**
  Out-of-support background vote injection and legacy shape-only affine inheritance produced 1,598 `NOISE_REJECT` / 34 `WEAK_COARSE` / 0 `CLEAN` classifications across 1,632 scans. (Previous `v1.0` registry erroneously stored empty-file SHA-256 `e3b0c442...`.)
- **Affected Reports:** `docs/SHOWCASE.md` Table 2, `results/ensemble_audit_summary.csv`.
- **Replacement:** `PENDING_PROSPECTIVE_RERUN`.

### 2. `QR-2026-002`: Unverified Multiphase Scanning Pairs Archive
- **Artifact Path:** `docs/manifests/multiphase_pairs.csv` (original location: `CancerVerse/multiphase_pairs.csv`)
- **Verified Exists:** `true` | **SHA-256:** `0c33d574c981ecce826f44c36837670e92bb4d910111151f3c7cd56a115e5a7c`
- **Generating Commit:** `historical_pre_b3ff512` | **Status:** `QUARANTINED_UNVERIFIED`
- **Defect Classification:** `UNVERIFIED_TEMPORAL_SESSION_PAIRING`
- **Invalidation Evidence:**
  1,545 archived pairs lack populated source/target exam dates; strict accession reconciliation shows 1,277/1,545 pairs have mismatched accession numbers and only 268 pass same-session verification.
- **Affected Reports:** `code/project10/datasets/multiphase_paired_dataset.py`, `results/project10/evaluation_reports/synthesis_metrics.csv`.
- **Replacement:** `results/project10/manifests/multiphase_pairs_verified_same_session.csv`.

### 3. `QR-2026-003`: Historical Lesion Utility Benchmark Output
- **Artifact Path:** `results/lesion_augmentation_benchmark_summary.json`
- **Verified Exists:** `false` (`PURGED_PRIOR_TO_AUDIT_50F493D`)
- **Generating Commit:** `historical_pre_b3ff512` | **Status:** `KNOWN_INVALID`
- **Defect Classification:** `GAUSSIAN_JITTER_FABRICATION_AND_UNMATCHED_BUDGET`
- **Invalidation Evidence:**
  Pre-remediation script substituted `Normal(0,5)`/`Normal(0,8)` jitter and copied real training labels (`y_syn = y_train_real`) under unmatched budgets; file purged before commit `50f493d`.
- **Affected Reports:** `docs/SHOWCASE.md` Section 5.
- **Replacement:** `benchmark_lesion_augmentation_utility_v2`.

### 4. `QR-2026-004`: Misaligned Nov 15 MedNeXt Phase 2 Checkpoints
- **Artifact Path:** `results/quarantine/misaligned_nov15_phase2_checkpoints/mednext/fold_0/best_mednext_phase2.pt` (original: `results/mednext_phase2/fold_0/best_mednext_phase2.pt`)
- **Verified Exists:** `true` | **SHA-256:** `8e3cb0fe6509e3c7fb91880d7496c6a0d04d9bc320ae9959862c66aff7fa460e`
- **Generating Commit:** `50f493d` | **Status:** `KNOWN_INVALID`
- **Defect Classification:** `MISALIGNED_AUTOLABEL_99_997PCT_IGNORE`
- **Invalidation Evidence:**
  Trained on pre-affine-fix autolabels where 507/513 masks were 100% `ignore_index=255`, leaving 46 usable pairs and 0.0854 Fold-0 Val Dice.
- **Affected Reports:** `results/mednext_phase2/fold_0..3/best_mednext_phase2.pt`, `results/jhu_radiologist_master_comparison.csv`.
- **Replacement:** `PENDING_PHASE2_RETRAIN_POST_AFFINE_FIX`.

### 5. `QR-2026-005`: Pre-Fix Clinical Turing Test Summary CSV
- **Artifact Path:** `results/project10/evaluation_reports/clinical_turing_test_summary.csv`
- **Verified Exists:** `true` | **SHA-256:** `bb73fcee677d13815ee7b0556c2ac8c3d9e1f0e8043e42a12ecd80a7af4271c8`
- **Generating Commit:** `historical_pre_b3ff512` | **Status:** `KNOWN_INVALID`
- **Defect Classification:** `EMPTY_MASK_EQUALS_ONE_BINARY_DICE_ARTIFACT`
- **Invalidation Evidence:**
  Oct 28 CSV pre-dates `np.nan` empty-mask gating; all 400 rows across all 4 GI organs contain strictly binary `{0.0, 1.0}` Dice values (spurious `0.9219` mean / `92.25%` pass rate).
- **Affected Reports:** `docs/SHOWCASE.md`, `results/project10/evaluation_reports/clinical_turing_test_chunk_*.csv`.
- **Replacement:** `PENDING_PROSPECTIVE_TURING_RERUN`.

### 6. `QR-2026-006`: Pre-Fix Contrast Perturbation Stress Test CSV
- **Artifact Path:** `results/project10/evaluation_reports/contrast_perturbation_stress_test.csv`
- **Verified Exists:** `true` | **SHA-256:** `39ea0459fa78b8368e4725430958f89224bb15764d1788ccfccd9db2d22ffd6b`
- **Generating Commit:** `historical_pre_b3ff512` | **Status:** `KNOWN_INVALID`
- **Defect Classification:** `EMPTY_ORGAN_SUPPORT_AND_CONTRADICTORY_SUMMARY`
- **Invalidation Evidence:**
  Stomach, Duodenum, and Colon are `NaN` across all 400 rows; only 7/50 (14.0%) Baseline scans have >=50 Small Bowel voxels while narrative summary claims `>95% mask retention` despite 6.0%/4.0% pass rates.
- **Affected Reports:** `results/project10/evaluation_reports/contrast_perturbation_summary.md`, `docs/SHOWCASE.md` Section 3.
- **Replacement:** `PENDING_PROSPECTIVE_STRESS_RERUN`.

### 7. `QR-2026-007`: Pre-Audit Dataset Annotation Completeness Summary
- **Artifact Path:** `results/dataset_annotation_completeness_summary.json`
- **Verified Exists:** `true` | **SHA-256:** `1c12b5468a7c376a5c40b280ea6af51f23bde2b1bab591fc37821a212007b9aa`
- **Generating Commit:** `historical_pre_b3ff512` | **Status:** `KNOWN_INVALID`
- **Defect Classification:** `VISIBLE_LABELS_CONFLATED_WITH_VERIFIED_REVIEW`
- **Invalidation Evidence:**
  Reports 1,621/1,632 (99.33%) complete GI cases in `CancerVerse_dbox` whereas live `audit_case()` returns `EXCLUDED_UNVERIFIED_METADATA` (0 `case_metadata.json` files on disk).
- **Affected Reports:** `results/dataset_annotation_completeness_audit.csv`.
- **Replacement:** `PENDING_CASE_METADATA_PROVENANCE`.
