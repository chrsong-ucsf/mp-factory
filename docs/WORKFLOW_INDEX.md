# Project 9A and Project 10 workflow index

See the [CHPC closeout runbook](CHPC_CLOSEOUT.md) for the nine-job Slurm workflow, required artifacts, restart instructions and final research report. Preview it with `python3 code/slurm_scripts/closeout.py`.

This index points to the scripts and default artifacts used by the 9A and 10
workflows. Inspect the scripts, input manifests, checkpoints, existing outputs,
and Slurm queue before submitting jobs. Paths under `results/` and `logs/` are
runtime artifacts. A script's presence does not establish that its prerequisites
or outputs are complete.

## Project 9A — GI segmentation

| Step | Entry point | Inputs and outputs |
| --- | --- | --- |
| Segment and cleanse | `code/slurm_scripts/run_totalseg_bdmap.sbatch`, `code/evaluation/evaluate_multi_model_ensemble.py` | TotalSegmentator and model predictions feed the ensemble audit, consensus masks, and triage. Check the selected batch script and audit CSV for the intended cohort. |
| Prepare weak labels | `code/evaluation/hard_threshold_autolabel.py` | Compares coarse labels with consensus and writes autolabels with ignore value 255 for conflicts. |
| Train Phase 2 MedNeXt | `code/slurm_scripts/run_mednext_phase2.sbatch` | Reads `results/ensemble_audit_summary.csv`, `results/ensemble_out/`, and `results/autolabel_out/`. Writes `results/mednext_phase2/fold_<fold>/`. |
| Predict | `code/slurm_scripts/run_predict_mednext_phase2.sbatch` | Writes `results/mednext_phase2_predictions/`. Check its checkpoint and data arguments for the intended fold and cohort. |
| Expert evaluation | `code/slurm_scripts/run_jhu_radiologist_eval_gpu.sbatch` | Evaluates against JHU radiologist masks and writes `results/jhu_radiologist_master_comparison.csv`. |

The GI label map is background 0, stomach 1, duodenum 2, small bowel 3, and
colon 4. Distinguish patient-held-out results from pooled training results when
reporting metrics.

## Project 10 — multi-phase synthesis and tumors

| Step | Entry point | Inputs and outputs |
| --- | --- | --- |
| Discover and register pairs | `run_p10_discovery.sbatch`, `run_p10_registration_array.sbatch` | Discovery writes manifests in `results/project10/manifests/`. The registration array uses the verified same-session pairs manifest and writes registered volumes and per-worker registration logs. |
| Stage 1 autoencoder | `run_p10_stage1_ae_ablation.sbatch` | Writes continuous autoencoder checkpoints under `results/project10/checkpoints/stage1_ae_ablation/`. |
| Stage 2 synthesis | `run_p10_stage2_synth.sbatch` | Reads `registration_log.csv`, TotalSegmentator masks, and a Stage 1 checkpoint. Defaults to `results/project10/checkpoints/stage2_synthesis_v2/`. |
| Sample and evaluate | `run_p10_sample_multiphase.sbatch`, `run_p10_evaluate_synthesis.sbatch`, `run_p10_evaluate_synthesis_merge.sbatch` | Sampling writes `results/project10/synthetic_volumes_v2/`. Evaluation merges to `results/project10/evaluation_reports/synthesis_metrics_v2.csv` and normally promotes it to `synthesis_metrics.csv`. |
| Downstream evaluation | `run_p10_clinical_turing_test_array.sbatch`, `run_p10_clinical_turing_merge.sbatch`, `run_contrast_perturbation_stress_test.sbatch` | Writes clinical Turing and contrast perturbation reports under `results/project10/evaluation_reports/`. Check shard coverage and case failures before interpreting merged results. |
| Tumor generation and audit | `run_p10_tumor_kinetics.sbatch`, `run_verify_tumor_kinetics.sbatch` | Uses `results/project10/synthetic_tumors/` and writes the kinetics summary under `results/project10/evaluation_reports/`. |
| Finalize | `run_finalize_project.sbatch` | Compiles manuscript tables, updates Showcase tables, and writes the release manifest. |

The Project 10 batch scripts in this table are under `code/slurm_scripts/`.
Use the same stable Stage 1 checkpoint for Stage 2 training and sampling. Check
the cleaned registration manifest, patient split, generated cohort coverage,
and checkpoint provenance before reporting results.

`code/slurm_scripts/submit_next_steps_pipeline.sh` prints a dependency graph by
default. Its `--skip_p9` option selects the Project 10 branch, while `--submit`
enqueues jobs. The launcher starts at Stage 2 and includes an independent tumor
kinetics audit. It does not perform discovery, registration, Stage 1 training,
or manifest auditing. Check `squeue` and the launcher's dependencies before
submission to avoid duplicating existing work.

## Slurm and verification

Use Slurm for heavy work, including CPU verification and tests. The standard
suite runner is `code/slurm_scripts/run_pytest.sbatch`. Logs are in `logs/`.
For a submitted job, use `squeue` for current state and `sacct` plus its output
and error logs for the final status. Do not infer artifact completeness solely
from a successful job state.
