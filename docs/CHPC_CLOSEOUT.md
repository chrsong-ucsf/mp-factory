# CHPC closeout for Projects 9A and 10

Run from a clean Git checkout on CHPC with the existing research data mounted.
The launcher uses Python 3.9+ and the standard library. Compute jobs activate
the existing Python 3.11 mp-factory environment through CBI and miniforge.
The submission host needs Git, squeue and sbatch. Use a fresh run ID.

```bash
cd /mnt/scratch/user/chrsong/mp-factory
git status --short
squeue --me
python3 code/slurm_scripts/closeout.py --run-id final01 --tumor-cohort "$COHORT" --tumor-evidence "$EVIDENCE"
python3 code/slurm_scripts/closeout.py --run-id final01 --tumor-cohort "$COHORT" --tumor-evidence "$EVIDENCE" --submit
```

The first invocation prints the graph without writing files or submitting work.
The second records Slurm IDs in `results/closeout/final01/jobs.json`. Do not
switch revisions, edit code or replace inputs while jobs are queued. The
launcher refuses a second active closeout. Check separately for other writers
to the data directories. No individual worker should run on a login node.

## Starting artifacts

This workflow finishes an existing study. Base model training, downloads,
registration, TotalSegmentator inference and procedural generation are upstream
steps described in [the workflow index](WORKFLOW_INDEX.md).

* Place Fold 0 MedNeXt and Swin-UNETR Phase 1 and Phase 2 weights under the
  four results directories listed in `code/evaluation/p9_closeout.py`.
  Provide `ensemble_audit_summary.csv`, `ensemble_phase2_audit_summary.csv`
  and `model_comparison_phase2.csv` under `results/`. A missing checkpoint-bound
  training manifest leaves overlap unknown.
* JHU needs corrected NRRDs in `JHU_data_radiologist_corrected/`, CTs from
  CancerVerse_dbox, CancerVerse_data or the JHU directory, and native raw
  TotalSegmentator v2 masks under `results/totalseg_gi_masks_bdmap/`.
  Missing cases are listed. At least one directly annotated case must be available.
* Put the original headered `registration_log.csv` under
  `results/project10/manifests/`. Each eligible pair needs a source CT under
  `CancerVerse/CancerVerse/` or `CancerVerse_dbox/`, a registered target,
  its matching `*_support.nii.gz` and a raw v2 mask under
  `results/totalseg_gi_masks/`. The audit requires full support on the 128³ crop.
  It never rewrites the registration log.
* Set `COHORT` to a provenance-bound replacement tumor cohort and `EVIDENCE`
  to its successful independent verification JSON. The legacy
  `results/project10/synthetic_tumors/` is not accepted by this workflow.
  The launcher binds cohort files, source audit, pilot and verification hashes;
  each worker checks for drift. Residual training waits for fresh tumor
  verification. Tumor source pairs and patients must also match the fresh audited
  training split; an excluded or held-out source stops the run. See
  `CLOSEOUT_STATUS.md` for current availability.

## Execution

| Job | Waits for | Evidence |
|---|---|---|
| preflight | — | Revision, environment and input hashes |
| tests | preflight | CPU pytest over tests and code, JUnit XML |
| qa | preflight | Pair audit, exclusions, source hashes, patient partitions |
| tumors | preflight, qa | Every saved lesion checked for host containment, geometry and HU, plus synthetic controls; source pairs and patients must belong to this run’s audited training split |
| p9 | tests | Four fresh predictions and two consensuses per eligible scan, matched with TotalSegmentator |
| train | qa, tests, tumors | Residual training log, last and best checkpoints |
| evaluate | train | Matched test predictions, per-pair CSV and patient estimates |
| stress | evaluate | Eight conditions on the first 50 or fewer sorted residual crops |
| release | p9, tumors, stress | Hash checks, matched coverage, FINAL_REPORT.md and release.json |

GPU jobs request one unrestricted GPU in the gpu partition. CPU jobs use
community, community_short and cpu with hpc_core. Slurm cancels invalid
dependencies. Keep adequate scratch space for native probability maps,
predictions and the evidence directory. The run contains patient-level files
and symlinks to protected datasets. Keep it on approved storage.

The default is 30 epochs. For an integration run supply `--epochs 1` and a
different ID. This still performs the other audits and the full test suite.
For a fourth, exploratory comparator add the following option to both preview
and submission using a new ID.

```bash
python3 code/slurm_scripts/closeout.py --run-id comparison01 --tumor-cohort "$COHORT" --tumor-evidence "$EVIDENCE" --diffusion-dir results/project10/synthetic_volumes_v2 --submit
```

Diffusion requires matching phase IDs, physical crop grids, sidecars, source
and mask hashes, consistent settings and accessible checkpoint files.
Mismatches stop evaluation. No diffusion retraining is scheduled.

## Monitoring and recovery

```bash
RUN=results/closeout/final01
cat "$RUN/jobs.json"
squeue --me
ls "$RUN/logs"
# Replace 123456 with the job ID from jobs.json
sacct -j 123456 --format=JobID,JobName,State,ExitCode,Elapsed,MaxRSS
```

Read `logs/<stage>_<jobid>.err` and the corresponding .out in the run directory.
QA writes exclusion reasons to audited_splits.json or audited_splits.failed.json
when the split is unusable. Tumor failures appear in tumors/summary.json.
After all jobs have stopped, retry interrupted work using the same settings.

```bash
python3 code/slurm_scripts/closeout.py --run-id final01 --tumor-cohort "$COHORT" --tumor-evidence "$EVIDENCE" --resume
python3 code/slurm_scripts/closeout.py --run-id final01 --tumor-cohort "$COHORT" --tumor-evidence "$EVIDENCE" --resume --submit
```

Completed stages are reused. Workers check upstream completion records and hashes.
Training resumes from the last complete epoch when available. Incomplete QA,
P9, tumor and evaluation outputs are renamed with a partial- prefix on retry.
Use a new run for changed inputs, code or settings. A partial submission leaves
already accepted jobs in Slurm and their IDs in jobs.json.

## Reading results

After the release job succeeds, submit the independent hash and provenance
recheck from the same committed revision (replace the run ID as needed):

```bash
sbatch --job-name=mp_verify_release --output=logs/closeout_verify_%j.out --error=logs/closeout_verify_%j.err code/slurm_scripts/run_closeout.sbatch results/closeout/final01 verify-release
```

Require a completed Slurm job with exit code zero before using the report. The
check verifies the release completion stamp, every manifest entry, upstream stage
records and frozen input evidence; it reads and rehashes source artifacts and
can be I/O-intensive. A mismatch requires investigation, not a replacement
manifest. `release.done.json` binds the report and the release manifest. `release.json` hashes run artifacts except logs, incomplete attempts,
the manifest itself and the subsequent release stamp. Review exclusions and
training overlap before interpretation. Historical production checks remain
available separately in `run_verify_production_results.sbatch` and apply to
a different inventory.

The patient hash retains the historical validation bucket (10%) and reserves
the next 10% for the residual test. The remainder trains the model. All three
must be populated and validation needs a portal/venous patient. The composite
checkpoint minimizes validation tissue MAE / 106 + (1 − Dice) + absolute
regional enhancement bias / 106. Test data do not select checkpoints.
Previous models may have seen these patients. A pooled training offset is
recorded when a test phase lacks training examples. Review the paired estimates
and eligible counts in evaluation/summary.json. Intervals use patient bootstrap
resampling and are omitted for single patients.

JHU comparisons are developmental. Propagated annotations can include motion
error. Consult p9/matched.csv for small-bowel output counts and per-organ scores.
Stress Dice measures model consistency. Tumor compliance measures programmed
kinetics and containment against segmentation masks. Neither establishes
clinical performance. The lesion inventory covers saved rows only, so failed
generation attempts absent from the manifest cannot be counted.
