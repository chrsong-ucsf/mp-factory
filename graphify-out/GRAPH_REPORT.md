# Graph Report - mp-factory  (2026-12-05)

## Corpus Check
- 174 files · ~2,075,598 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 99 file(s) not represented in the graph (top: .sbatch 85, .nrrd 6, .csv 5)

## Summary
- 1551 nodes · 3342 edges · 113 communities (71 shown, 42 thin omitted)
- Extraction: 95% EXTRACTED · 5% INFERRED · 0% AMBIGUOUS · INFERRED: 161 edges (avg confidence: 0.88)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `06f10b94`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- MultiPhaseTumorAugment
- evaluate_multi_model_ensemble.py
- discover_multiphase_cohort.py
- generate_showcase.py
- run_scaling_sweep.py
- evaluate_gi_masks.py
- test_active_learning.py
- torch
- register_multiphase_pairs.py
- test_hard_threshold_autolabel.py
- autoencoder_3d.py
- tempfile
- PART III: Master Publication Tables (Tables 1–4)
- unified_gastro_dataset.py
- evaluate_synthesis.py
- MultiPhaseVolumeDataset
- DDIMSampler
- Full Scientific & Technical Consistency Audit: MultiPhase-GI (`mp-factory`)
- test_audit_remediation_regressions.py
- train_swin_unetr.py
- eval_scaling_checkpoints.py
- audit_phase1_gi.py
- AnatomyConditionalSynthesisNet
- stress_test_contrast_perturbation.py
- Tensor
- train_mednext.py
- pandas
- train_swin_unetr_phase2.py
- _ResBlock3D
- TestPipelineDryRun
- train_mednext_phase2.py
- nibabel
- sys
- pytest
- run_clinical_turing_test.py
- torch_nn
- train_stage2_synthesis.py
- verify_production_results.py
- json
- sbatch_train_mednext.sh
- train_full_anchor_4gpu.sh
- run_p10_discovery.sh
- 2. Detailed Per-Scan Clinical Annotations
- eval_option_a.sh
- eval_option_b.sh
- submit_scaling_sweep.sh
- train_full_anchor.sh
- evaluate_jhu_radiologist_gpu.py
- run_step4_boundary_split.py
- glob
- MarginalDiceCELoss
- numpy
- DiffusionSchedule
- test_ensemble_evaluation.py
- os
- Subagent task catalog
- compute_scaling_law.py
- compare_models.py
- BDMAP Radiologist Mask Reuse Notes
- run_totalsegmentator_batch.py
- schema_mapping.py
- generate_multiphase_tumors.py
- multiphase_tumor_kinetics.py
- benchmark_p9_independent_study.py
- benchmark_lesion_augmentation_utility.py
- Production Verification & Forensic Audit Report
- fix_phase1_and_consensus_affines.py
- finalize_manuscript_and_docs.py
- merge_chunks
- 🛠️ Key Scripts & Execution Pipelines
- time
- Quarantined Artifact Inventory
- argparse
- load_anatomy_mask
- assemble_or_get_mask
- AGENTS.md — Workspace Architecture & Project Guide
- 1. Generative Multi-Phase Contrast CT & Anatomical Invariance Audit
- hard_threshold_autolabel.py
- sample_multiphase_diffusion.py
- main
- test_production_evaluate_synthesis_idle_workers_emit_empty_shards_and_merge
- pathlib
- project_wide_sanity_check.py
- preprocess_single_volume
- adjusted_rand_score_fast
- MultiPhaseTumorGenerated
- generate_audit_from_predictions.py
- Project 9A and Project 10 workflow index
- MultiPhase-GI Post-Remediation Verification Summary
- compute_diversity_weights
- build_arg_parser
- submit_next_steps_pipeline.sh
- test_synthesis_merge_revalidates_support_mask_hash
- test_deterministic_patient_hashing_immune_to_attrition
- test_cross_stage_patient_fold_assignment_zero_leakage
- test_audit_reaudit_metric_row_identity_and_evaluator_contract
- test_audit_reaudit_worker_manifest_ownership_and_idle_worker
- audit_p10_csv.sh
- test_evaluate_subject_zero_foreground_quarantined_to_noise_reject
- test_production_evaluate_multi_model_ensemble_npz_probability_resampling_and_fail_closed
- test_production_evaluate_synthesis_summary_aggregation_and_merge_smoke
- test_production_evaluate_synthesis_ssim_unsupported_pixels_ignored

## God Nodes (most connected - your core abstractions)
1. `evaluate_subject()` - 28 edges
2. `merge_worker_csvs()` - 22 edges
3. `MarginalDiceCELoss` - 21 edges
4. `verify_project10_synthesis_and_kinetics()` - 20 edges
5. `_dataset()` - 18 edges
6. `AsymmetricPDCELoss` - 18 edges
7. `normalize_to_gi_classes()` - 17 edges
8. `mp-factory README` - 16 edges
9. `MultiphasePairedDataset` - 14 edges
10. `fit_scaling_models()` - 13 edges

## Surprising Connections (you probably didn't know these)
- `7. `QR-2026-007`: Pre-Audit Dataset Annotation Completeness Summary` --references--> `audit_case()`  [INFERRED]
  docs/QUARANTINE_REGISTRY.md → code/evaluation/audit_dataset_completeness.py
- `8. Prioritized, Non-Destructive Remediation Roadmap` --references--> `compute_betti0_numpy()`  [INFERRED]
  docs/FULL_SCIENTIFIC_TECHNICAL_AUDIT_50f493d_2026-11-17.md → code/evaluation/benchmark_p9_independent_study.py
- `3. Recommended Action Plan & Implementation Steps` --references--> `AsymmetricPDCELoss`  [INFERRED]
  JHU_data_radiologist_corrected/radiologist_clinical_feedback.md → code/training/asymmetric_loss.py
- ``[P9-P1-3]` Runtime `NameError` Bugs & Unimplemented Independent Benchmarking` --references--> `compute_betti0_numpy()`  [INFERRED]
  docs/FULL_SCIENTIFIC_TECHNICAL_AUDIT_50f493d_2026-11-17.md → code/evaluation/benchmark_p9_independent_study.py
- `5. Historical Re-Audit Closure Matrix (`F01–F13` from `b3ff512`)` --references--> `fit_scaling_models()`  [INFERRED]
  docs/FULL_SCIENTIFIC_TECHNICAL_AUDIT_50f493d_2026-11-17.md → code/evaluation/compute_scaling_law.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Automated 3D Segmentation Workflows** — code_prediction_run_totalsegmentator_batch, code_slurm_scripts_run_totalseg, code_slurm_scripts_run_totalseg_bdmap, code_slurm_scripts_run_totalseg_gi_array, agents_totalsegmentator [EXTRACTED 1.00]

## Communities (113 total, 42 thin omitted)

### Community 0 - "MultiPhaseTumorAugment"
Cohesion: 0.18
Nodes (3): _make_ellipsoid_mask(), _make_tumor_geometry(), MultiPhaseTumorAugment

### Community 1 - "evaluate_multi_model_ensemble.py"
Cohesion: 0.11
Nodes (14): compute_betti_0(), compute_classification_metrics(), compute_composite_score(), compute_ece(), compute_hd95_fast(), compute_input_fingerprint(), compute_surface_metrics(), compute_volumetric_metrics() (+6 more)

### Community 2 - "discover_multiphase_cohort.py"
Cohesion: 0.22
Nodes (3): build_manifest(), normalise_date(), parse_args()

### Community 3 - "generate_showcase.py"
Cohesion: 0.07
Nodes (14): plot_curves(), apply_ct_window(), generate_comparison_figure(), generate_tumor_showcase_figure(), main(), apply_window(), generate_interactive_3d_html(), main() (+6 more)

### Community 4 - "run_scaling_sweep.py"
Cohesion: 0.06
Nodes (20): build_model(), build_transforms(), compute_dice_hd95(), _compute_hd95_numpy(), create_dummy_cohort(), determine_mask_schema(), evaluate_radiologist_true_dice(), _extract_3d_boundaries() (+12 more)

### Community 5 - "evaluate_gi_masks.py"
Cohesion: 0.06
Nodes (31): download.sbatch, run_evaluation.sbatch, run_totalseg.sbatch, run_totalseg_bdmap.sbatch, run_totalseg_gi_array.sbatch, smoke_test.sbatch, main.py (SyntheticTumors trainer), mp-factory README (+23 more)

### Community 6 - "test_active_learning.py"
Cohesion: 0.08
Nodes (7): 6. Monitoring & Active Learning, ActiveLearningOrchestrator, ActiveLearningPool, UncertaintyEstimator, test_active_learning_orchestrator(), test_active_learning_pool(), test_uncertainty_estimator()

### Community 7 - "torch"
Cohesion: 0.15
Nodes (12): AsymmetricPDCELoss, compute_dice_hd95(), test_compute_dice_smoke(), compute_dice_hd95(), test_compute_dice_hd95_smoke(), test_asymmetric_penalty_fn_gt_fp(), test_gradient_flows_to_backbone(), __init__() (+4 more)

### Community 8 - "register_multiphase_pairs.py"
Cohesion: 0.14
Nodes (9): affine_registration(), bspline_registration(), load_sitk_image(), main(), parse_args(), register_pair(), resample_support_to_fixed(), resample_to_fixed() (+1 more)

### Community 9 - "test_hard_threshold_autolabel.py"
Cohesion: 0.18
Nodes (8): resolve_human_label(), _require_nibabel(), test_autolabel_e2e_synthetic(), test_ignore_index_consistency(), test_organ_classes(), test_resolve_human_label_combined(), test_resolve_human_label_none(), test_resolve_human_label_segmentations()

### Community 10 - "autoencoder_3d.py"
Cohesion: 0.15
Nodes (7): AutoEncoder3DConfig, build_autoencoder(), denormalise_hu(), reconstruction_loss(), main(), parse_args(), setup_ddp()

### Community 11 - "tempfile"
Cohesion: 0.31
Nodes (6): _sample_audit(), test_build_manifest_clean(), test_build_manifest_with_weak(), test_manifest_ignore_index_match(), test_manifest_no_use_weak(), test_roundtrip_dataloader()

### Community 12 - "PART III: Master Publication Tables (Tables 1–4)"
Cohesion: 0.09
Nodes (22): 1. Executive Summary & Clinical Scope, 2. Anatomical Standards & Physical Windowing, 3-Plane Orthoview & JHU Radiologist Concordance, 4. Interactive 3D WebGL Viewers & Asset Downloads, 5. Conclusions & Verification Playbook, 6. Reproducibility, Cohort Provenance & Data Availability Limitations, A. Standalone Interactive 3D HTML Viewers, B. Standard 3D Surface Meshes (Wavefront `.obj`) (+14 more)

### Community 14 - "evaluate_synthesis.py"
Cohesion: 0.06
Nodes (19): build_evaluation_cohort_manifest(), compute_cohort_manifest_run_id(), compute_file_sha256(), compute_metrics_3d(), find_matching_real_file(), load_nifti(), main(), merge_worker_csvs() (+11 more)

### Community 15 - "MultiPhaseVolumeDataset"
Cohesion: 0.15
Nodes (5): normalise_hu(), _center_crop_pad(), MultiPhaseVolumeDataset, _resample_to_isotropic(), test_stage1_dataset_patient_grouping_and_fail_closed()

### Community 17 - "Full Scientific & Technical Consistency Audit: MultiPhase-GI (`mp-factory`)"
Cohesion: 0.05
Nodes (27): GRN, LayerNorm, MedNeXt, MedNeXtBlock, 1. Executive Verdict & 4-Axis System Health Matrix, 2. Causal Failure-Propagation Diagrams, 3. Project 9 Scientific & Technical Findings (`P0–P3`), 4-Axis System Health Matrix (Dual-State View) (+19 more)

### Community 18 - "test_audit_remediation_regressions.py"
Cohesion: 0.03
Nodes (32): test_audit_reaudit_arch_model_id_contradiction_rejected(), test_audit_reaudit_factory_architecture_contradiction(), test_audit_reaudit_named_run_actual_evaluation_merge_and_verifier(), test_eval_scaling_checkpoints_absent_organ_nan(), test_eval_scaling_checkpoints_model_dispatch_explicit_and_fail_closed(), test_historic_reconciliation_exact_counts(), test_merge_ensemble_chunks_rejects_conflicting_duplicate_subjects(), test_multiphase_diffusion_sampling_rejects_contradictory_phase_mappings() (+24 more)

### Community 19 - "train_swin_unetr.py"
Cohesion: 0.12
Nodes (5): discover_dataset(), get_transforms(), GIDataset, main(), RemapGILabelTargets

### Community 20 - "eval_scaling_checkpoints.py"
Cohesion: 0.07
Nodes (25): build_eval_model_for_manifest(), evaluate_checkpoint(), extract_patient_id(), find_validation_cases(), main(), ManifestDict, validate_checkpoint_manifest(), test_legacy_resume_continues_epoch_and_lr_without_new_fields() (+17 more)

### Community 21 - "audit_phase1_gi.py"
Cohesion: 0.27
Nodes (6): compute_betti_0(), compute_clustering_metrics(), compute_hd95_fast(), discover_pairs(), evaluate_case_pair(), main()

### Community 23 - "stress_test_contrast_perturbation.py"
Cohesion: 0.15
Nodes (7): apply_perturbation(), compute_binary_dice(), generate_markdown_report(), main(), plot_robustness_curves(), run_model_inference(), test_production_stress_test_contrast_perturbation_summary_df_no_name_error()

### Community 25 - "train_mednext.py"
Cohesion: 0.14
Nodes (6): discover_dataset(), get_intensity_transform(), get_transforms(), GIDataset, main(), test_phase1_dataset_organ_mask_physical_resampling()

### Community 26 - "pandas"
Cohesion: 0.13
Nodes (14): main(), diagnose_failure_cause(), main(), build_table_1(), build_table_2(), build_table_3(), build_table_4(), fmt_md_mean_std() (+6 more)

### Community 27 - "train_swin_unetr_phase2.py"
Cohesion: 0.14
Nodes (6): DiceCEWithIgnoreLoss, discover_phase2_dataset(), FixLiarLabelAffined, get_transforms(), main(), RemapGILabelTargets

### Community 28 - "_ResBlock3D"
Cohesion: 0.20
Nodes (3): _DownBlock3D, _ResBlock3D, _UpBlock3D

### Community 30 - "train_mednext_phase2.py"
Cohesion: 0.10
Nodes (6): DiceCEWithIgnoreLoss, discover_phase2_dataset(), FixLiarLabelAffined, get_transforms(), main(), RemapGILabelTargets

### Community 31 - "nibabel"
Cohesion: 0.12
Nodes (7): diagnose(), verify_predictions(), fix_consensus(), fix_gi_mask(), test_corrupted_probability_rejection(), test_probability_geometry_round_trip(), test_t05_registration_loader_and_session_separation()

### Community 32 - "sys"
Cohesion: 0.10
Nodes (9): discover_ct_files(), get_preprocessing(), main(), discover_ct_files(), get_preprocessing(), main(), inspect_label(), FixLiarLabelAffined (+1 more)

### Community 33 - "pytest"
Cohesion: 0.12
Nodes (20): MultiphasePairedDataset, _dataset(), test_corrupt_mask_does_not_return_zero_sample(), test_full_body_mask_requires_version_provenance(), test_full_body_totalseg_ids_map_to_gi_labels(), test_insufficient_patch_target_support_is_rejected(), test_low_full_body_ids_do_not_pass_as_gi_labels(), test_malformed_ok_row_raises() (+12 more)

### Community 34 - "run_clinical_turing_test.py"
Cohesion: 0.06
Nodes (17): build_arg_parser(), _build_preprocessing(), discover_jhu_cts(), fetch_missing_jhu_from_hf(), find_totalseg_mask(), _load_clean_state_dict(), main(), _run_model_on_cts() (+9 more)

### Community 35 - "torch_nn"
Cohesion: 0.19
Nodes (4): manual_mean_dice(), post_label_fn(), post_pred_fn(), test_val_loop_smoke()

### Community 36 - "train_stage2_synthesis.py"
Cohesion: 0.13
Nodes (8): checkpoint_sha256(), load_stage1_autoencoder(), main(), mask_conditioning_identity(), parse_args(), restore_stage2_checkpoint(), setup_ddp(), stage2_checkpoint_payload()

### Community 37 - "verify_production_results.py"
Cohesion: 0.06
Nodes (22): compile_and_verify_manuscript_tables(), compute_cohort_manifest_run_id(), generate_production_report(), main(), sha256_file(), _trim_memory(), verify_datasets(), verify_ensemble_and_manifests() (+14 more)

### Community 38 - "json"
Cohesion: 0.10
Nodes (9): audit_case(), main(), test_t03_schema_compatibility_and_provenance_separation(), test_t04_lesion_benchmark_fail_closed_and_leakage(), test_t08_spatial_support_normalization(), test_t09_quarantine_registry_integrity(), test_lesion_utility_benchmark_data_unavailable(), test_p9_independent_study_gating() (+1 more)

### Community 39 - "sbatch_train_mednext.sh"
Cohesion: 0.33
Nodes (5): CUDA_DEVICE_ORDER, OMP_NUM_THREADS, PYTHONPATH, PYTORCH_CUDA_ALLOC_CONF, sbatch_train_mednext.sh script

### Community 40 - "train_full_anchor_4gpu.sh"
Cohesion: 0.33
Nodes (5): MASTER_ADDR, MASTER_PORT, NCCL_TIMEOUT, PYTHONUNBUFFERED, train_full_anchor_4gpu.sh script

### Community 42 - "2. Detailed Per-Scan Clinical Annotations"
Cohesion: 0.18
Nodes (10): 1. Multi-Phase Mask Propagation Matrix, 2. Detailed Per-Scan Clinical Annotations, 3. Recommended Action Plan & Implementation Steps, `BDMAP_00242131` (Source Image: `note1.png`), `BDMAP_00242133` (Source Image: `note2.png`), `BDMAP_00242134` (Source Image: `note2.png`), `BDMAP_00242136` (Source Image: `note2.png`), `BDMAP_00394224` (Source Image: `notes3_for224.png`) (+2 more)

### Community 56 - "evaluate_jhu_radiologist_gpu.py"
Cohesion: 0.15
Nodes (7): compute_betti_0(), compute_gpu_tensor_metrics(), compute_hd95_fast(), find_jhu_dir(), run_gpu_evaluation(), evaluate_jhu_set(), test_production_jhu_gpu_evaluation_physical_resampling_and_artifacts()

### Community 57 - "run_step4_boundary_split.py"
Cohesion: 0.38
Nodes (3): main(), process_subject(), _worker_process()

### Community 58 - "glob"
Cohesion: 0.36
Nodes (3): find_ct_file(), main(), main()

### Community 59 - "MarginalDiceCELoss"
Cohesion: 0.13
Nodes (9): MarginalDiceCELoss, 7. Infrastructure, SLURM, Test Suite & Packaging Audit, test_benchmark_p9_independent_study_betti0_and_affine(), test_marginal_loss_fully_supervised(), test_marginal_loss_heterogeneous_batch(), test_marginal_loss_ignore_index(), test_marginal_loss_missing_class_no_false_negative_penalty(), test_t01_marginal_loss_heterogeneous_batch_and_fail_closed() (+1 more)

### Community 60 - "numpy"
Cohesion: 0.19
Nodes (11): remap_prediction_labels(), compute_spatial_uncertainty(), normalize_prediction_mask(), test_ensemble_does_not_infer_schema_from_low_full_body_values(), test_ensemble_preserves_native_gi_mask(), test_ensemble_recognizes_totalseg_name_case_insensitively(), test_ensemble_rejects_unknown_full_body_schema(), test_ensemble_remaps_default_totalseg_and_ignores_non_gi_ids() (+3 more)

### Community 62 - "test_ensemble_evaluation.py"
Cohesion: 0.31
Nodes (6): triage_case(), _require_nibabel(), test_export_dataset_splits(), test_full_pipeline_mock(), test_triage_boundary_conditions(), test_triage_case_rules()

### Community 63 - "os"
Cohesion: 0.16
Nodes (8): build_manifest(), main(), audit_manifest_and_volumes(), build_arg_parser(), check_subtype_compliance(), main(), run_dynamic_containment_suite(), write_markdown_report()

### Community 64 - "Subagent task catalog"
Cohesion: 0.50
Nodes (3): Cluster and pipeline, Project 10, Subagent task catalog

### Community 65 - "compute_scaling_law.py"
Cohesion: 0.15
Nodes (8): compute_metrics(), exp_model(), fit_scaling_models(), log_model(), power_law(), `[P9-P1-3]` Runtime `NameError` Bugs & Unimplemented Independent Benchmarking, test_t07_scaling_law_patient_axis_and_safeguard(), test_scaling_law_patient_cluster_bootstrap()

### Community 66 - "compare_models.py"
Cohesion: 0.15
Nodes (8): dice_score(), find_totalseg_mask(), is_validation_subject(), load_aligned_prediction(), load_ground_truth(), main(), test_production_compare_models_displaced_ground_truth_resampling(), test_compare_models_val_fold_and_totalseg_remap()

### Community 69 - "run_totalsegmentator_batch.py"
Cohesion: 0.24
Nodes (6): BodyMaps, CancerVerse, mp-factory, SyntheticTumors, TotalSegmentator, main()

### Community 70 - "schema_mapping.py"
Cohesion: 0.18
Nodes (7): check_physical_overlap(), compute_world_bounding_box(), detect_schema(), normalize_to_gi_classes(), resample_label_to_reference(), test_physical_coordinate_alignment_displaced_grid_probe(), test_schema_mapping_canonical_totalseg_v1_and_v2()

### Community 71 - "generate_multiphase_tumors.py"
Cohesion: 0.21
Nodes (6): extract_host_parenchyma_mask(), find_and_extract_host_parenchyma(), find_organ_mask(), load_nifti_volume(), main(), test_production_tumor_host_discovery_organ_search()

### Community 72 - "multiphase_tumor_kinetics.py"
Cohesion: 0.15
Nodes (4): _add_texture_noise(), apply_kinetics(), _get_ring_mask(), PhaseEnhancement

### Community 73 - "benchmark_p9_independent_study.py"
Cohesion: 0.20
Nodes (7): compute_betti0_numpy(), compute_dice_numpy(), compute_hd95_numpy(), generate_qualitative_review_template(), paired_cluster_bootstrap(), run_benchmark(), test_t06_surface_hd95_and_permutation()

### Community 74 - "benchmark_lesion_augmentation_utility.py"
Cohesion: 0.18
Nodes (5): check_data_availability(), compute_cluster_bootstrap_auc(), compute_paired_permutation_test(), parse_args(), run_benchmark()

### Community 75 - "Production Verification & Forensic Audit Report"
Cohesion: 0.13
Nodes (14): 1. Cryptographic Checkpoint Fingerprints (SHA-256), 2. Raw Datasets & Expert Ground Truth Accounting, 3. Phase 3 Batch Segmentations (1,632 Scans), 4. Multi-Model Ensemble Consensus & Data Cleansing (Foreground Gating), 5. Project 10 Multiphase Generative Synthesis & Lesion Kinetics, 6. Official Manuscript Publication Tables (Compiled Deliverables), 7. Audit Conclusion & Boundaries, Executive Summary & Verification Gates (+6 more)

### Community 76 - "fix_phase1_and_consensus_affines.py"
Cohesion: 0.26
Nodes (6): compute_monai_ras_affine_and_shape(), main(), repair_subject(), repair_volume_header(), save_nifti_atomic(), to_3d()

### Community 77 - "finalize_manuscript_and_docs.py"
Cohesion: 0.27
Nodes (6): build_arg_parser(), collect_artifact_records(), main(), sha256_file(), sync_showcase_tables(), write_summary_markdown()

### Community 78 - "merge_chunks"
Cohesion: 0.17
Nodes (6): main(), merge_chunks(), test_ensemble_merge_rejects_missing_provenance_by_default(), test_ensemble_merge_rejects_provenance_conflict(), test_ensemble_schema_rejects_missing_or_blank_subject_id(), test_merge_ensemble_chunks_rejects_missing_vs_present_provenance()

### Community 79 - "🛠️ Key Scripts & Execution Pipelines"
Cohesion: 0.18
Nodes (9): 1. Data Ingestion & Management, 2. Automated 3D Segmentation, 3. Multi-Model Ensemble & Automated Data Cleansing, 4. Model Training (Phase 1 & Phase 2 Distillation), 5. Comparison & Expert Validation, 7. Synthetic Tumor Submodule (`code/SyntheticTumors/`), 🛠️ Key Scripts & Execution Pipelines, verify_dataset_integrity() (+1 more)

### Community 80 - "time"
Cohesion: 0.27
Nodes (5): get_progress(), main(), display_status(), main(), parse_job_log()

### Community 81 - "Quarantined Artifact Inventory"
Cohesion: 0.18
Nodes (10): 1. `QR-2026-001`: Historical Ensemble Phase 3 Audit Summary, 2. `QR-2026-002`: Unverified Multiphase Scanning Pairs Archive, 3. `QR-2026-003`: Historical Lesion Utility Benchmark Output, 4. `QR-2026-004`: Misaligned Nov 15 MedNeXt Phase 2 Checkpoints, 5. `QR-2026-005`: Pre-Fix Clinical Turing Test Summary CSV, 6. `QR-2026-006`: Pre-Fix Contrast Perturbation Stress Test CSV, 7. `QR-2026-007`: Pre-Audit Dataset Annotation Completeness Summary, Purpose (+2 more)

### Community 82 - "argparse"
Cohesion: 0.29
Nodes (4): main(), process_chunk(), process_subject(), main()

### Community 83 - "load_anatomy_mask"
Cohesion: 0.20
Nodes (5): load_anatomy_mask(), test_production_load_anatomy_mask_physical_alignment_and_strict_gating(), test_production_sample_multiphase_diffusion_empty_mask_dirs_rejected_when_required(), test_production_strict_inference_candidate_fallback(), test_production_totalseg_schema_precedence()

### Community 84 - "assemble_or_get_mask"
Cohesion: 0.20
Nodes (5): assemble_or_get_mask(), compute_file_sha256(), test_merged_organ_cache_invalidation_on_tampered_output(), test_scaling_merged_mask_cache_invalidation_and_fail_closed(), test_scaling_sweep_organ_merger_and_producer_schema()

### Community 86 - "AGENTS.md — Workspace Architecture & Project Guide"
Cohesion: 0.22
Nodes (8): AGENTS.md — Workspace Architecture & Project Guide, 📂 Codebase Directory Layout, ⚙️ Configuration & Environment Setup, 📝 Conventions for Agents, Data & Output Locations (cluster), Environment Activation (HPC), 📌 Repository Overview, 🔁 Typical End-to-End Run

### Community 87 - "1. Generative Multi-Phase Contrast CT & Anatomical Invariance Audit"
Cohesion: 0.22
Nodes (9): 1. Generative Multi-Phase Contrast CT & Anatomical Invariance Audit, 2. 4D Procedural Multi-Phase Tumor Perfusion Kinetics ($N = 1,990$ Lesions), 3. Downstream Model Segmentation Tolerance to Attenuation Shifts & Scanner Noise, Methodological Note on Metric Interpretation & Empty-Mask Gating, PART II: Project 10 — Multi-Phase Contrast CT Synthesis & 4D Tumor Kinetics, Population-Scale Perfusion Dynamics ($N = 1,990$ Lesions), Quantitative Perturbation Tolerance Benchmarks ($N = 50$ Cases, 400 Evaluations with Empty-Mask Gating), Visual Case Study: Hepatocellular Carcinoma (HCC) 4D Hemodynamics (+1 more)

### Community 90 - "main"
Cohesion: 0.25
Nodes (4): checkpoint_sha256(), filter_registered_files(), main(), test_p10_stage2_latent_scale_and_sampler_filtering()

### Community 91 - "test_production_evaluate_synthesis_idle_workers_emit_empty_shards_and_merge"
Cohesion: 0.14
Nodes (4): test_production_evaluate_synthesis_idle_workers_emit_empty_shards_and_merge(), test_production_evaluate_synthesis_merge_rejects_csv_only_transfer_without_completion_proof(), test_production_evaluate_synthesis_merge_requires_run_id_consistency(), test_production_evaluate_synthesis_repartition_named_run_preserves_case_uniqueness()

### Community 93 - "project_wide_sanity_check.py"
Cohesion: 0.38
Nodes (3): audit_section(), check_nifti_sample(), main()

### Community 94 - "preprocess_single_volume"
Cohesion: 0.29
Nodes (3): preprocess_single_volume(), preprocess_ct(), test_production_common_spatial_unification()

### Community 98 - "Project 9A and Project 10 workflow index"
Cohesion: 0.40
Nodes (4): Project 10 — multi-phase synthesis and tumors, Project 9A and Project 10 workflow index, Project 9A — GI segmentation, Slurm and verification

### Community 99 - "MultiPhase-GI Post-Remediation Verification Summary"
Cohesion: 0.50
Nodes (3): Checkpoints Inventory, Evaluation Artifacts Inventory, MultiPhase-GI Post-Remediation Verification Summary

## Knowledge Gaps
- **16 isolated node(s):** `PYTHONUNBUFFERED`, `PYTHONPATH`, `CUDA_DEVICE_ORDER`, `PYTORCH_CUDA_ALLOC_CONF`, `OMP_NUM_THREADS` (+11 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 718 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **42 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `1. Generative Multi-Phase Contrast CT & Anatomical Invariance Audit` connect `1. Generative Multi-Phase Contrast CT & Anatomical Invariance Audit` to `Tensor`, `train_stage2_synthesis.py`?**
  _High betweenness centrality (0.056) - this node is a cross-community bridge._
- **What connects `PYTHONUNBUFFERED`, `PYTHONPATH`, `CUDA_DEVICE_ORDER` to the rest of the system?**
  _16 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `evaluate_multi_model_ensemble.py` be split into smaller, more focused modules?**
  _Cohesion score 0.1103448275862069 - nodes in this community are weakly interconnected._
- **Why does `PART II: Project 10 — Multi-Phase Contrast CT Synthesis & 4D Tumor Kinetics` connect `1. Generative Multi-Phase Contrast CT & Anatomical Invariance Audit` to `PART III: Master Publication Tables (Tables 1–4)`?**
  _High betweenness centrality (0.054) - this node is a cross-community bridge._
- **Should `generate_showcase.py` be split into smaller, more focused modules?**
  _Cohesion score 0.06753006475485661 - nodes in this community are weakly interconnected._
- **Why does `load_stage1_autoencoder()` connect `train_stage2_synthesis.py` to `autoencoder_3d.py`, `DiffusionSchedule`, `1. Generative Multi-Phase Contrast CT & Anatomical Invariance Audit`?**
  _High betweenness centrality (0.047) - this node is a cross-community bridge._
- **Should `run_scaling_sweep.py` be split into smaller, more focused modules?**
  _Cohesion score 0.06183574879227053 - nodes in this community are weakly interconnected._