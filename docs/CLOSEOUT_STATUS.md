# Project 9A and 10 closeout status

## Current closeout assessment

The replacement pilot completed successfully; research closeout is not finished. The input audit covered 52 training-partition candidates: 49 had eligible liver crops and 45 had eligible pancreas crops. The pilot generated one lesion of each of the four types. Its independent verifier reported that all four passed its implemented geometry, containment, intensity and procedural-kinetics checks. Regression job `3590742` passed 234 tests. These results are integration evidence, not clinical validation.

Before any full-cohort generation, record and verify the actual geometry backend and its source hash, and establish producer-bound provenance for the host-label schema. The current host-label schema is an assumption, not verified producer-bound provenance. Fail closed if either lineage cannot be established. Repeat the pilot with verified lineage and independently review its evidence before scale-up. The full cohort, fresh smoke closeout, full residual experiment and final release have not been run.

## Replacement cohort work in progress

- Started from clean revision `7336295`; no closeout jobs active. The shared scratch filesystem reported 1.3 PiB available and approximately 17.3 billion free inodes (filesystem-wide figures, not a personal quota guarantee). Original tumor outputs remain untouched.
- Candidate audit job `3590686` uses `code/project10/kinetics/audit_replacement_inputs.py` at revision `931bc46` and writes `results/project10/tumor_replacement/input_audit_v1/{config.json,candidates.jsonl}`. Logs: `logs/tumor_input_3590686.{out,err}`. It selects one NCCT per subject from the prior audited residual-training partition, checks frozen input hashes, crop geometry, and resampled liver/pancreas label counts. It records the TotalSegmentator v2 label assumption explicitly because historical producer provenance is not checkpoint-bound. Do not consume incomplete output as a verified source inventory.
- JHU remains a one-patient developmental comparison, with unknown Phase 1 checkpoint-bound overlap. Historical tumor outputs are not eligible for release.
- Revision `5a49a1f` adds a versioned pilot generator, independent lesion verifier, and explicit replacement-cohort/evidence selection in the closeout launcher. The launcher makes residual training depend on tumor verification. These changes remain subject to Slurm tests and pilot review.
- Regression `3590742` is queued/running; `logs/pytest_3590742.{out,err}`. Pilot generation `3590746` waits for both `3590686` and `3590742`; logs `logs/tumor_pilot_3590746.{out,err}`, output `results/project10/tumor_replacement/pilot_v1/`. Independent pilot verification `3590750` waits for generation and writes `results/project10/tumor_replacement/pilot_v1_audit/summary.json` and `lesions.csv`; logs `logs/tumor_pilot_verify_3590750.{out,err}`. Verify actual Slurm states and evidence before proceeding. No full cohort or residual run has been submitted.
- Regression `3590742` completed successfully: 234 tests passed. At the last inspection source audit `3590686` was running; the pilot and verifier were pending on dependencies. Before using pilot evidence to generate the cohort, review exact candidate/type attempt coverage and record the actual geometry backend and its source hash: the procedural engine may use the optional untracked SyntheticTumors implementation or its ellipsoid fallback. Strengthen these checks and retest if necessary. The current host-label interpretation is an explicit v2 assumption, not producer-bound schema provenance.
- Follow-up accounting: input audit `3590686`, pilot generation `3590746`, and pilot verifier `3590750` all completed with exit code 0. The audit covered 52 training-partition candidates: 49 liver-eligible and 45 pancreas-eligible. The pilot covers all 208 candidate/type combinations exactly once: four generated, 16 excluded for insufficient host on crop, and 188 not selected for the pilot. Independent pilot evidence reports all four lesions passed its implemented geometry, containment, intensity, directional-kinetics and synthetic-control checks, with zero recorded failures. See `pilot_v1_audit/summary.json` and `pilot_v1/attempts.json`. This is a preliminary integration pilot, not clinical validation or a full cohort; the backend provenance and schema limitations above remain unresolved before progression.

Last updated: 2026-12-11 (Pacific). This is an execution tracker, not a final research report.

## Completed

- Confirmed that `29fa91ea0efce3e64eaf0a7562d4cb3630d7676d` is the checked-out revision and read the closeout runbook, workflow index, showcase and launcher.
- Inspected the queue, recent accounting, input inventories and existing residual artifacts. The required four Fold 0 weights, audit CSVs, registration manifest and tumor manifest exist. Existence alone does not establish validity.
- Submitted a separate one-epoch integration run, `smoke_20261211`, using the closeout DAG. It runs regression tests, complete input QA and lesion audit, and exercises the matched JHU and residual evaluation paths. Its results must not be reported as final model performance.
- Prior relevant completed jobs include JHU Fold 0 inference/evaluation `3517305`/`3517308` and Project 10 preliminary input audit `3522916`; their outputs have not yet been accepted as closeout evidence. Earlier synthesis sampling had failed shards `3436221_0`, `_1` and `_6`, later rerun as `3451110`; successful scheduler status does not prove scientific comparability.

## Active and pending jobs

The following first-smoke jobs were accepted but preflight failed and dependent jobs left the queue. Consult `squeue` and `sacct` for current state. All closeout logs are `results/closeout/smoke_20261211/logs/<stage>_<jobid>.{out,err}`; IDs and settings are also in its `jobs.json` and `config.json`.

| Stage | Slurm ID | Dependencies |
|---|---:|---|
| preflight | 3582746 | none |
| tests | 3582747 | preflight |
| QA | 3582748 | preflight |
| tumors | 3582749 | preflight |
| JHU matched benchmark | 3582750 | tests |
| one-epoch residual train | 3582751 | QA, tests |
| residual evaluation | 3582752 | train |
| segmentation stress | 3582753 | evaluation |
| smoke release | 3582754 | JHU, tumors, stress |

The pre-existing job `3580951` was running residual training from the older two-way manifest, with logs `logs/p10_residual_3580951.{out,err}` and outputs in `results/project10/checkpoints/ncct_residual_resume_3526277/`. Its five-hour allocation began at 12:04 Pacific; do not overwrite its files. Backup jobs `3581052` and `3581790` were pending on dependencies. The smoke and prior training have distinct output directories and different split definitions.

## Failures and limitations

- Smoke preflight `3582746` failed: the cluster environment's `pip freeze` cannot import `pip._internal.req.constructors`. The log also reports a missing `httpx._urls` during an optional Hugging Face import. Dependent stages did not run. The launcher now inventories installed package metadata without calling pip; regression and environment compatibility remain to be checked in a fresh smoke run.
- Previous residual job `3526277` failed with a stale NFS file handle while reading a source CT. Job `3580951` resumes historical training in a separate directory; its historical checkpoint restarted optimizer and scaler, as recorded in its log.
- The pre-existing `results/project10/manifests/audited_splits.json` explicitly says only three cases received input audit and has no test split. It is not the full QA required for closeout, and the old run cannot establish held-out residual performance.
- Phase 1 checkpoint training manifests were not found beside the Fold 0 weights. Phase 2 manifests exist, but checkpoint binding and patient overlap still need verification. Do not call JHU independent validation without evidence.
- The smoke run omits diffusion pending verification of phase, grid, sidecars and checkpoint provenance against its audited cohort. No new results have yet been verified.

## Corrected smoke submission

Run `smoke_20261211b` uses committed revision `59ccafd`, one epoch, and no diffusion comparator. The full DAG was resubmitted after the first attempt stopped. Logs follow `results/closeout/smoke_20261211b/logs/<stage>_<jobid>.{out,err}`; check `jobs.json` and Slurm for current states.

Preflight `3582763` failed because installed distribution metadata includes incomplete entries; dependent jobs left the queue. The inventory implementation is being corrected to retain incomplete entries and their paths rather than discarding them. The import and test gates remain in force.

| Stage | Job ID | Dependencies |
|---|---:|---|
| preflight | 3582763 | none |
| tests | 3582764 | preflight |
| QA | 3582765 | preflight |
| tumors | 3582766 | preflight |
| JHU | 3582767 | tests |
| train | 3582768 | tests, QA |
| evaluate | 3582769 | train |
| stress | 3582770 | evaluate |
| release | 3582771 | JHU, tumors, stress |

The third smoke run `smoke_20261211c` uses revision `7ad98a7` and retains incomplete distribution metadata and its location. Logs are `results/closeout/smoke_20261211c/logs/<stage>_<jobid>.{out,err}`.

Final accounting: preflight, tests, QA, JHU, train, evaluate and stress completed; tumor audit failed and release was cancelled on its dependency. The optional Hugging Face import warning appears in the preflight log; `environment.json` retains the installed package inventory.

| Stage | Job ID | Dependencies |
|---|---:|---|
| preflight | 3582789 | none |
| tests | 3582790 | preflight |
| QA | 3582791 | preflight |
| tumors | 3582792 | preflight |
| JHU | 3582793 | tests |
| train | 3582794 | tests, QA |
| evaluate | 3582795 | train |
| stress | 3582796 | evaluate |
| release | 3582797 | JHU, tumors, stress |

### Results and blockers from the third smoke

- Tests `3582790`: 230 passed. QA `3582791`: 128 of 138 pairs retained; 10 excluded for missing crop support or unusable GI conditioning. Splits contain 92/19/17 pairs and 47/10/7 patients in train/validation/test, respectively.
- JHU `3582793`: completed on only one scan from one patient; ten scans were excluded for missing CTs. The Phase 2 training manifests match their checkpoints and record no overlap for this selected case, but Phase 1 checkpoint training overlap is unknown. This is a limited developmental result.
- One-epoch smoke training `3582794`, evaluation `3582795` and stress `3582796` completed. Evaluation covers 17 test pairs from seven patients and the NCCT, phase-shift and residual methods; no diffusion comparison was run. The stress output covers 17 crops and eight conditions and measures segmenter consistency. These are smoke outputs, not final model results.
- Tumor audit `3582792` verified only 2 of 1,990 manifest rows. It reported 1,301 voxel-count/volume failures and 687 missing-host-or-outside-host failures; synthetic controls passed. These are audit failure categories, not established root causes. Inspect saved masks, manifest and host provenance before deciding how to remediate. Release `3582797` was cancelled due to this failed dependency; no closeout release was produced.
- Historical residual job `3580951` timed out at five hours during validation after completing epoch 19 of 30. `last_residual.pt` and the training log are preserved in `results/project10/checkpoints/ncct_residual_resume_3526277/`. Its old split cannot serve as the new held-out closeout experiment.

## Next executable steps

The following recovery sequence supersedes the generic steps below wherever they conflict. The historical tumor inventory remains blocked from release.

1. Preserve the original lesion volumes, master and worker manifests, row-level diagnostics and logs. Do not replace the master with worker rows. Verify the current checkout, available storage, queue and input artifacts before making changes.
2. Audit candidate source images and liver and pancreas host masks. Record identities, physical grids, label schema and content hashes. Account for rejected or unavailable inputs. If no suitable inputs are available, document the blocker and stop dependent generation.
3. Implement a provenance-bound generation and independent audit workflow using a fresh, versioned output directory. Bind every lesion to its source image, selected host mask, transform or resampling details, generator revision and parameters, seed, saved mask and phase-image hashes. Prevent output collisions and concurrent writers. Recompute saved voxel counts, physical volumes, intensities, geometry, containment and kinetic summaries independently, with explicit failures and exclusions.
4. Generate a small pilot covering all four lesion types through Slurm. Inspect the outputs and run the independent audit, including meaningful failure controls. Fix defects and repeat until the pilot passes before generating the replacement cohort. Do not claim clinical realism from procedural checks.
5. Generate and independently audit the replacement cohort under its own immutable run identity. Record attempted, completed, failed and excluded cases. Keep prior artifacts intact and publish no release until the evidence supports the cohort.
6. Update the closeout launcher to select and freeze the replacement tumor cohort explicitly. Ensure residual training depends on successful verification of that cohort, and bind the selected cohort and audit evidence into the release provenance. Test dependency and failure behavior.
7. On a consistent committed revision, run the regression suite and a fresh one-epoch closeout smoke through Slurm. Review the logs, exclusions, JHU coverage, split identities and release evidence. Only after the smoke passes and is reviewed, submit the full residual experiment on the new patient-disjoint split. The historical 19-hour estimate is provisional; preserve same-run checkpoint resume.
8. Complete the final matched evaluation and release verification. Describe the single-case JHU evaluation as developmental and Phase 1 training overlap as unknown until checkpoint-bound evidence establishes otherwise. Record job IDs, paths, results and unresolved limitations here.

1. Inspect Slurm accounting and logs for every smoke stage, including failed dependency cancellations. Confirm the environment preflight and test suite actually pass.
2. Review QA exclusions and patient separation, JHU matched coverage and checkpoint-bound overlap, tumor failures, comparison metrics and robustness coverage. Investigate and fix root causes without weakening gates. Preserve all partial artifacts.
3. Once all smoke jobs have stopped, commit any necessary reviewed code changes and rerun the affected smoke stages on a consistent revision. Do not change the Git revision while the closeout DAG is active: each worker enforces the submitted commit.
4. After a successful smoke and review, run full training with a fresh ID and frozen audited inputs; avoid duplicating verified work where provenance permits. Check whether existing diffusion crops satisfy all matching requirements before including them.
5. Generate and validate the full release, patient-level uncertainty, publication tables and figures; reconcile README and Showcase historical claims, then commit code and documentation only. Keep patient-level data, checkpoints, logs and research artifacts out of Git.

## Follow-up investigation, 2026-12-11

- Checkout began at `105ebf1` with a staged advisor document. During this session the shared branch changed to a line containing advisor commits `1c459b5` and `277b647`, but missing `105ebf1` and the earlier preflight fixes. Those advisor changes were preserved; the tracker and preflight changes were restored from `105ebf1` on the new branch. Check the current Git log before running the closeout.
- Regression job `3590430` passed 230 tests including the independent-check test, on the then-current branch. Eight CPU shards `3590431_0` through `_7` completed, as did merge `3590469`. The complete row-level report is `results/project10/diagnostics/tumor_audit_20261211/rows.jsonl`; shard files and `summary.json` are alongside it. Per-row hashes record the mask, phase images, selected host where available, and original manifest. Original inputs, audit and logs were not changed.
- All 1,990 saved lesion masks were binary and nonempty; all phase images had matching geometry and finite values. Overlapping checks found 1,301 voxel-count and physical-volume mismatches, 1,792 cases without a usable host selected, and 189 outside-host cases among 198 with a selected host. NCCT, arterial and venous intensity mismatches occurred in 1,191, 1,204 and 1,196 rows respectively. Only two rows had no recorded failure. See the summary for combinations, performed checks and subtype breakdown; an unperformed containment check is not a pass.
- Targeted forensic job `3590485` inspects examples of each lesion type and failure class, the two passing types, candidate host labels on the lesion grid, worker-manifest rows and synthesis sources. Expected output: `results/project10/diagnostics/tumor_audit_20261211/forensic_examples.json`; logs: `logs/tumor_forensics_3590485.{out,err}`. Review before regenerating or relabeling data. The current generator writes fixed output names without an overwrite guard, but that does not establish the historical cause.
- Forensic job `3590485` completed. For one voxel-mismatch example of each subtype, the saved mask count matched the corresponding worker CSV and disagreed with the master CSV (HCC 40,292 vs 10,509; hemangioma 14,451 vs 21,406; metastasis 4,959 vs 27,957; PDAC 7,788 vs 15,023). The two passing examples matched their master counts. In sampled missing-host cases, the current candidate mask had no liver or pancreas labels on the lesion grid. In sampled containment failures, the entire PDAC lesion or much of the liver lesion lay outside the applicable current host label. These observations do not prove whether the historical host mask or geometry changed; original lineage is not bound by saved hashes. A generator preflight now refuses known output and worker-manifest collisions, but it cannot establish or repair historical provenance.
- Worker comparison `3590564` completed: `worker_comparison.json` records the six worker CSV hashes and matching counts per row. Of the 1,301 master-versus-mask count mismatches, all matched a worker row: 685 had two worker rows, one matching the master and another the saved mask; 616 had one available worker row matching the mask but not the master. Across all 1,990 rows, six had no matching worker count. The evidence establishes mixed or stale manifest entries, but does not by itself recover host provenance or prove which run produced each image. Preserve all versions and avoid silently replacing the master with worker rows.
- After restoring closeout preflight and adding the generator overwrite guard, Slurm regression `3590526` passed 232 tests; logs are `logs/pytest_3590526.{out,err}`. The guard detects existing filenames at preflight; it is not a locking mechanism for concurrent writers. No new closeout release has been submitted.
- JHU search `3590441` completed with no matching CT candidates in `CancerVerse/CancerVerse`, `CancerVerse_dbox` or `JHU_data_radiologist_corrected`; `/mnt/scratch/user/chrsong/CancerVerse_data` is unavailable. See `results/diagnostics/jhu_search_20261211/candidates.txt` and `logs/jhu_search_3590441.{out,err}`. No additional CT identity or alignment can be checked from this search. Retain the single-case developmental benchmark and unknown Phase 1 overlap pending checkpoint-bound records or verified CTs.
- Resource planning: historical job `3580951` used a five-hour GPU allocation, resumed at epoch 12, completed epoch 19 and timed out during epoch 20 validation. The one-epoch new-split smoke took 37m45s including startup, input verification and validation. A 30-epoch new-split run may take on the order of 19 GPU hours, subject to I/O, hardware and validation frequency; the launcher's 24-hour allocation warrants monitoring and potentially same-run checkpoint resume. The old checkpoint cannot establish the new patient-disjoint experiment. Do not submit full training or a fresh closeout until the tumor blocker and smoke prerequisites are resolved.

## Additional provenance and resource checks

- Full candidate audit and matching pilot: revision `10adb44` provides the scripts. Host audit `3594816` targets 52 candidates on one GPU and was running when checked; pilot `3594817` depends on its success, and independent audit `3594818` depends on the pilot. Both were pending. Outputs are `results/project10/tumor_replacement/{input_audit_full_v1,pilot_fullaudit_v1,pilot_fullaudit_v1_audit}/`, including `pilot_fullaudit_v1_audit/summary.json`. Logs: `logs/tumor_hosts_3594816.{out,err}`, `logs/tumor_pilot_fullaudit_v1_3594817.{out,err}`, and `logs/tumor_pilot_fullaudit_v1_verify_3594818.{out,err}`. These jobs bind their runtime sources by hash. Review their outputs before submitting the full cohort.
- V4 pilot outcome: host `3594697`, tests `3594698`, generation `3594699` and independent verification `3594700` completed with exit code 0. `pilot_v4_audit/summary.json` reports four generated lesions, one per type, four excluded candidate/type attempts, no failures, and passing synthetic controls. The recorded geometry backend is ellipsoid and the host lineage is `totalsegmentator-native-binary-v1`. These procedural checks are integration evidence, not clinical validation. Generation and verifier logs report an optional `httpx._urls` import warning. Full regression `3594683` predates later code changes, so rerun it on the revision chosen for closeout. A fresh source audit and pilot covering the same expanded audit are being prepared; no full cohort or closeout has been submitted.
- The residual trainer receives the audited registration manifest, splits and segmenter as inputs; it does not consume the replacement tumor cohort. Tumor verification is a closeout scheduling and provenance gate for training and release, rather than a tumor-data input to the residual model.
- Latest V4 accounting: host `3594697` and targeted tests `3594698` completed successfully; pilot `3594699` was running and verifier `3594700` pending on it when checked. Job completion alone does not establish that the pilot evidence passes independent review.
- Revision `d7926f3` adds a pilot-to-cohort lineage comparison helper; its targeted test `3594702` passed (logs `logs/tumor_pilot_subset_3594702.{out,err}`). The helper is not yet integrated into the cohort generator. The existing gate requires the pilot and full candidate-audit hashes to be identical, but the V4 pilot audit has only two candidates. Integration must establish and record pilot-to-cohort source compatibility and review the generator source-hash change before a full cohort can proceed. No full cohort has been submitted.
- V4 retry, 2026-12-12: integrity job `3594692` identified incomplete scikit-image and TotalSegmentator installations; deeper nnUNet and scikit-image import preflight `3594695` passed with an isolated exact-version overlay. Logs: `logs/tumor_env_integrity_3594692.{out,err}` and `logs/tumor_host_envcheck_v4_3594695.{out,err}`. Revision `f1a7df4` binds overlay files, including binaries, into host-producer evidence. Host job `3594697` was running when checked; targeted lineage tests `3594698` passed three tests. Pilot `3594699` depends on both, and independent verifier `3594700` depends on the pilot; both were pending. Logs: `logs/tumor_hosts_3594697`, `logs/tumor_lineage_v4_test_3594698`, `logs/tumor_pilot_v4_3594699`, and `logs/tumor_pilot_v4_verify_3594700`, each with `.out` and `.err` suffixes. Outputs are `results/project10/tumor_replacement/{input_audit_v4_pilot,pilot_v4,pilot_v4_audit}/`. Review completed evidence before scale-up; no full cohort or fresh closeout has been submitted.
- Latest follow-up, 2026-12-12: host production `3591530` failed before inference because the environment could not import `urllib3.util.url`; preserve its partial `input_audit_v2_pilot/CV_00000571/` directory and `logs/tumor_hosts_3591530.{out,err}`. Targeted lineage tests `3591531` passed three tests; dependent generation `3591532` and verification `3591533` were cancelled. No verified v2 pilot or full replacement cohort resulted. An isolated dependency overlay is being prepared under `results/project10/tumor_replacement/host_env_v3/`; its source hashes must be bound into producer evidence before retry. Retry in a fresh output directory and review host provenance, all four lesion types and independent verification before scale-up.
- Revision `36c69f5` adds Slurm release-provenance verification. Full regression `3594683` passed 238 tests; logs are `logs/pytest_3594683.{out,err}`. Overlay import preflight `3594684` passed (`urllib3` 2.8.0, `httpx` 0.28.1); logs are `logs/tumor_host_envcheck_3594684.{out,err}`. Revision `d347bd1` binds overlay package source and metadata hashes and versions into host producer evidence.
- V3 host retry `3594686` failed before inference on missing `skimage.data._fetchers`, despite the earlier import preflight; preserve partial `results/project10/tumor_replacement/input_audit_v3_pilot/` and `logs/tumor_hosts_3594686.{out,err}`. Targeted tests `3594687` passed three tests (`logs/tumor_lineage_v3_test_3594687.{out,err}`); dependent pilot `3594688` and audit `3594689` were cancelled.
- Follow-up pilot jobs at revision `f6a589b` were configured for host production `3591530` and targeted tests `3591531`, followed by generation `3591532` and verification `3591533`; their actual outcomes are recorded above. Planned output paths were `results/project10/tumor_replacement/{input_audit_v2_pilot,pilot_v2,pilot_v2_audit}/`.
- Historical host-mask producer: `code/slurm_scripts/run_totalseg_gi_array.py` targets the replacement candidates' `results/totalseg_gi_masks/<case>_gi_mask.nii.gz` paths and calls TotalSegmentator with `fast=True` and `ml=True`. It skips existing files and records no producer version, model weights or input/output hashes, so the script does not bind any particular mask to its label schema. The similarly named `run_totalseg.py` writes to a different directory. This does not resolve the host provenance gate.
- Historical diffusion metadata: all 17 pairs in `smoke_20261211c/evaluation/summary.json` have volumes and sidecars under `results/project10/synthetic_volumes_v2/`. Each sidecar's pair name, target phase, NCCT hash and mask hash matches the audited metadata, and all specify the same diffusion checkpoint hash `7e2851e27aaad377c0b546acaa68d3ff5eaed3c55c2db825862dac57340653f2`, autoencoder hash `07cf1f5d7f38ff1b62366890858d91c43538720d321336739d4d64a4c9e66542`, 50 steps, scale 0.29528585034189847 and clamp 6. This is a metadata check: current volume hashes, physical grids, checkpoint files and evaluator gates have not been verified, and no diffusion comparison was run. `logs/p10_stage2_synth_3439873.out` reports Stage 2 training on the same 138-pair registration manifest (119 train, 19 validation). The test split is held out only from residual training; diffusion independence is not established, and the exact checkpoint-bound Stage 2 split requires verification.
- The GPU partition reports a four-day maximum and accepts `qos=gpu`; the launcher requests 24 hours for residual training, so its requested duration is within the partition limit. The current association lists `gpu` among its QOS options. These settings do not guarantee dispatch or runtime. Shared filesystem reporting shows 1.3 PiB free and about 17.25 billion free inodes; personal quota could not be verified, so this does not guarantee capacity for either run.
- Same-run resume is implemented: the launcher resumes incomplete training from that run's `train/last_residual.pt` and requires the original revision and configuration. The trainer checks input provenance and restores model, optimizer, scheduler, scaler, random states and training history. It saves at completed epochs, so an interrupted epoch must be repeated. This mechanism has not yet been demonstrated for the forthcoming full run.
