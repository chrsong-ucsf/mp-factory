# Priority 2 — Patient-held-out residual synthesis

## Prompt for HPC Codex

Work from the CHPC checkout. Determine whether the residual model reduces portal-venous source-defined tissue MAE versus **both** unchanged NCCT and a training-only phase shift on identical supported crops. Treat this as a standalone study. Keep the joint release gates intact. Exclude historical diffusion and procedural tumors from this comparison.

### 1. Establish the inputs

```bash
cd /mnt/scratch/user/chrsong/mp-factory
git status --short
git rev-parse HEAD
squeue --me
ls -l results/project10/manifests/registration_log.csv results/mednext_phase2/fold_0/best_mednext_phase2.pt
```

Find the approved Priority 1 ledger, split, exclusions, prior exposure flags and hashes. Record their exact paths. Stop production if missing, ambiguous or changed. Preserve old runs. Check competing writers, allocation and quota. Keep patient-level files on approved storage. Run every workload, hash audit and test through Slurm. Follow AGENTS.md. Never poll on timers.

### 2. Implement these changes before submission

* Extend `code/project10/training/build_audited_manifest.py` to consume the ledger and verify frozen assignments instead of repartitioning. Bind each pair to verified same-session evidence, canonical patient, phase, source, original target, transformation, registered target, warped support and producer-verified GI mask schema. Reject missing or unknown phase/status, mismatched hashes, missing deformation diagnostics, folding and unsupported crops. Require independent registration review with predeclared criteria for the primary cohort. Report provisional cases separately. Account for every input and exclusion by patient and phase. Stop on leakage or changed assignments. Check nonempty portal training, validation and test groups.
* Propagate ledger and schema verification through `train_ncct_residual.py` and `code/project10/evaluation/evaluate_ncct_residual.py`. Require matching checkpoint provenance, exact split identities and complete method coverage. Keep the existing patient-weighted training phase offset. Reject a pooled fallback for the primary phase. Add signed prediction minus target bias per organ on fixed source masks, record missing organs and denominators. Retain patient-paired summaries. MedNeXt agreement is secondary. Report its training exposure separately.
* Add a standalone Slurm launcher with dry run, immutable run config, revision and input hashes, unique directories, job IDs and logs. Reuse environment setup from `code/slurm_scripts/run_p10_ncct_residual.sbatch`. Its current bare trainer call and five-hour limit are unsuitable for this workflow. The existing `closeout.py` ties training to tumor verification and selects the composite checkpoint. Leave it unchanged. Use CPU partition `community,community_short,cpu` with QOS `hpc_core` and GPU partition/QOS `gpu` with one GPU, no pinning. Budget full training from measured timings. Use same-run epoch resume only with identical configuration.
* Add positive and failure tests for cross-split patients, swapped images, unknown schema, failed alignment, missing baseline, repeated patients, signed bias, zero differences, missing organs and test leakage into offsets or checkpoint choice. Commit code, tests and protocol only. Submit `sbatch --parsable code/slurm_scripts/run_pytest.sbatch`. Inspect accounting and `logs/pytest_<id>.{out,err}` before proceeding.

### 3. Run the study

Use these **existing** command forms inside separate Slurm workers after implementing the changes. Supply the new ledger arguments to each worker. Set R to a fresh absolute study directory, EPOCHS and SPLIT from the frozen config. Create the parent directory only. Use afterok dependencies and explicit evidence checks between stages.

```bash
set -euo pipefail
export PYTHONPATH="$PWD/code:${PYTHONPATH:-}"
SEG=results/mednext_phase2/fold_0/best_mednext_phase2.pt
M="$R/registration_log_audited.csv"
S="$R/audited_splits.json"
python -u code/project10/training/build_audited_manifest.py --manifest results/project10/manifests/registration_log.csv --out-manifest "$M" --out-splits "$S"
python -u code/project10/training/train_ncct_residual.py --manifest "$M" --splits "$S" --segmenter "$SEG" --epochs "$EPOCHS" --out-dir "$R/train"
python -u code/project10/evaluation/evaluate_ncct_residual.py --manifest "$M" --splits "$S" --segmenter "$SEG" --checkpoint "$R/train/best_residual_hu.pt" --split "$SPLIT" --out-dir "$R/evaluation"
```

Treat smoke, full training and test scoring as three separate prompts, 3A, 3B and 3C. In 3A run one epoch with validation only. Verify the manifest, offsets, matched predictions, grids, finite outputs, patient counts, and hand-check a paired difference. Freeze the primary protocol and analysis code before opening test results. In 3B use a new run for 30 epochs, validation every five epochs, seed 42 and lowest patient-mean portal validation tissue MAE. This proposed selection aligns with the primary endpoint. Verify the winning epoch from the log. In 3C score the reserved test set once. Previously examined test outcomes or development exposure make the result exploratory. Never replace failed test cases.

### 4. Decide and archive

For each patient average portal pair MAEs within method over the same source tissue voxels (−175 < HU < 250). Subtract each baseline from residual, then average patient differences equally. Report each paired estimate, patient bootstrap 95% interval, individual differences and leave-one-patient-out sensitivity. Preserve all pairs within sampled patients. Predeclare a precision or sample-size target from independent development data before test access. For a superiority claim require adequate precision, unexposed patients, complete coverage and both upper interval limits below zero. Otherwise report uncertainty or worsening by comparator. With few patients show raw paired differences and treat bootstrap intervals as descriptive. Report other phases, signed bias, SSIM, PSNR and model consistency separately. No clinical equivalence claim follows.

Archive the frozen protocol, ledger digest, environment, commit, job IDs, logs, exclusions, `audited_splits.json`, training history, selected checkpoint digest, `evaluation/metrics.csv`, `evaluation/summary.json`, prediction hashes and independently recomputed contrasts. On failure preserve partial evidence, stop dependent jobs and report the exact failed gate. Return a short result table with patient and pair counts, uncertainty, exposure and limitations. If jobs remain active return IDs, paths and the next evidence check.

### 5. Optional diffusion comparison after the primary study

Keep this separate from the primary result. Reconcile the historical 138-pair inventory, actual training rosters, validation use, scale estimation, checkpoints and sampling sidecars. Quarantine unknown exposure. Residual test buckets 1000–1999 fall inside the historical Stage 2 training rule. Add a regression that reproduces this collision and proves its rejection.

If a comparison is warranted, choose a fresh untouched common cohort or train both stages anew using the ledger. Replace independent hash selection in code/project10/training/train_stage1_autoencoder.py and train_stage2_synthesis.py and check all upstream conditioning models. Bind a single immutable Stage 1 digest across Stage 2 and sampling. Compute latent scaling on training patients alone. Verify normalization and HU round trips, support, orientation, crop, conditioning and reconstruction on validation data before diffusion. Separate autoencoder error from denoising error. Check the exact sampling steps, seeds and clamp. Verify every shard against the expected pair list and reject missing, duplicated or stale predictions. Evaluate all methods on identical patients, phases and tissue support with the same patient-level statistics. Do not tune on the residual test outcomes. If prior examination influenced design, label the comparison exploratory or reserve new patients.
