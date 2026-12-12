# Priority 3 — GI segmentation and independent evaluation

## Prompt for HPC Codex

Determine whether Phase 2 improves four-organ segmentation over its parent and TotalSegmentator. Keep historical JHU development, pseudo-label quality control and independent expert testing separate. Work under `/mnt/scratch/user/chrsong/mp-factory`. Follow AGENTS.md and the handoff's authorization limits. The commands below describe future Slurm work. No new results are implied.

### 1. Freeze inputs and check feasibility

```bash
cd /mnt/scratch/user/chrsong/mp-factory || exit 1
git status --short
git rev-parse HEAD
squeue -u "$USER"
run="results/p9_review/$(date -u +%Y%m%dT%H%M%SZ)_$(git rev-parse --short HEAD)"
mkdir -p logs results/p9_review
mkdir "$run" || exit 1
printf '%s\n' "$run"
```

Use Priority 1's frozen patient ledger, splits, reference review status and mask eligibility records. Record their hashes and revision in this run. Join every CT, phase, label, teacher and student prediction by verified scan identity and patient. Quarantine missing or contradictory joins. Do not hash scan IDs as patient IDs. If Priority 1 is incomplete, proceed with code and synthetic tests only. Return a missing-input list.

Reconcile the 11 expected JHU scans against `PROPAGATION_MAP` in `code/evaluation/evaluate_jhu_radiologist_gpu.py`. Check approved CT roots on compute nodes. Adapt `code/slurm_scripts/search_jhu_inputs.sbatch` before reuse. Its fixed output and ten-ID filter cannot serve as a fresh inventory. Derive IDs from the map, record unavailable roots separately, write to a fresh run directory and check candidate identity, physical orientation, field of view, HU and reference labels. Never substitute another phase for a missing native CT. Record direct versus propagated references and the source annotation per phase. The prior smoke recovered one scan. Retain a case review if that remains true.

### 2. Repair supervision and prove the fixes

Implement the following changes before new training. These are requirements for this experiment, not existing CLI options.

1. Wire Priority 1 inputs through both architectures' Phase 1 and Phase 2 trainers in `code/training/`, their launchers, and `code/evaluation/p9_closeout.py`. Reject train/validation/test patient intersections across phases, warm starts, teacher training and pseudo-label production. Bind checkpoint, parent weights, selection set, split, actual sampled IDs, label sources and teacher versions by hash. Unknown upstream exposure limits historical models to development. Require a fresh run if an intended warm start is absent.
2. Remove filename-based gold weighting in `train_mednext_phase2.py` and `train_swin_unetr_phase2.py`. A CT basename cannot establish supervision. Never use JHU evaluation cases for training. Require verified expert masks for any separate supervised arm. Use explicit reviewed classes and spatial support in both loss and validation. Require WEAK autolabels from `code/evaluation/hard_threshold_autolabel.py` and preserve 255 through transforms. Skip and count unusable targets. Forbid consensus fallback.
3. In `code/evaluation/evaluate_multi_model_ensemble.py` and downstream split export, dataset loading and trainers, enforce Priority 1's per-organ eligibility. Report each organ's supported volume, missingness, component counts and ignored fraction. Distinguish true absence, cropped anatomy and model failure. Identical single-organ masks must never certify a complete four-organ target. Reconcile the archived 1,632 Phase 3 rows and 34 WEAK IDs in `docs/manifests/` against actual masks if available. All 34 had positive consensus component counts only for small bowel. Trace one failed and one usable case through label mapping, native prediction, resampling, vote, autolabel and final transformed target. Stop training on unexplained class loss.
4. Extend `tests/test_p9_closeout.py` and add trainer and ensemble regressions. Include perfect four-organ agreement, valid background, empty and single-organ consensus, unreviewed organs, ignored voxels, missing weak label, CT posing as gold, one patient under two scan IDs, unknown parent, mismatched affine and corrupt prediction. Assert expected exclusions and metrics through production loaders and scoring.

After review, commit code and tests only. Check for duplicate jobs first. When authorized submit from the repository root.

```bash
sbatch --parsable code/slurm_scripts/run_pytest.sbatch
```

Review `logs/pytest_<jobid>.{out,err}`, test counts and skips plus `sacct -j JOBID --format=JobID,State,ExitCode,Elapsed`. Resolve failures before GPU work. Record submitted IDs and return without timers.

### 3. Run the matched development benchmark

Existing `code/evaluation/p9_closeout.py` requires the four Fold 0 paths in CHECKPOINTS, raw native TotalSegmentator v2 masks in `results/totalseg_gi_masks_bdmap`, and three CSV inventories under results (`ensemble_audit_summary`, `ensemble_phase2_audit_summary`, `model_comparison_phase2`). Verify their provenance first. Keep the historical inputs immutable. The following standalone command uses existing defaults. Adapt it to the new ledger interface after implementation. Use the run value recorded in step 1.

```bash
: "${run:?restore run directory from step 1}"
sbatch --parsable --partition=gpu --qos=gpu --gres=gpu:1 --cpus-per-task=12 \
  --mem=96G --time=04:00:00 --output=logs/p9_review_%j.out --error=logs/p9_review_%j.err \
  --export=ALL,P9_RUN="$run" <<'JOB'
#!/bin/bash
set -eo pipefail
module load CBI
module load miniforge3/26.3.2-3
eval "$(mamba shell hook --shell bash)"
mamba activate /mnt/scratch/user/chrsong/envs/mp-factory
export PYTHONPATH="$PWD:$PWD/code:${PYTHONPATH:-}"
python -u code/evaluation/p9_closeout.py --out-dir "$P9_RUN/jhu"
JOB
```

Use existing `--require-all` when testing completeness of the 11-scan inventory. Never silently drop it to claim completeness. Inspect `cohort.json`, `metrics.csv`, `matched.csv` and `summary.json`. Require exactly seven unique model rows per eligible scan, identical reference and grid, native small-bowel counts, and explicit exclusions. Separate direct and propagated analyses. No direct case means blocked. A complete historical cohort still represents development.

### 4. Test the scientific question

Before viewing independent outcomes, freeze the primary student, baseline, patient-level endpoint, minimum meaningful gain, organ harm margins, sample-size rationale and missing-output policy. If retraining is necessary, adapt `run_mednext.sbatch`, `run_swin_unetr.sbatch`, `run_mednext_phase2.sbatch` and `run_swin_unetr_phase2.sbatch` under `code/slurm_scripts/` to fresh paths and the ledger. Compare matched initializations and budgets with a continued Phase 1 control. Generate training pseudo-labels out of fold. Select checkpoints only on validation patients. Record seed-specific results.

Use `code/evaluation/benchmark_p9_independent_study.py` as the starting point. Its existing arguments are `--independent_gt_dir --teacher_dir --majority_dir --ensemble_dir --student_dir --out_dir`, each followed by a path. Do not use `--eval_historical_dev` for independent testing. Add the paired parent and continued-training controls, ledger checks, reviewed-class handling and coverage accounting before submission. Require fresh directly reviewed, untouched patients. If unavailable, stop at development and report the needed cohort.

Report paired Dice differences and HD95 in mm by organ, model failures and denominators, averaging repeated scans within patient before patient resampling. Report both-empty separately and penalize missed present organs. Never replace undefined distances with zero. Report uncertainty by patient, not scan or seed. Claim improvement only if the prespecified paired criteria and organ safeguards pass. Otherwise report inconclusive or adverse results. Preserve job logs, revision, manifests, hashes, exclusions and per-patient tables under controlled storage. Return aggregate findings, evidence paths and unresolved blockers. Never commit patient records, results or logs.
