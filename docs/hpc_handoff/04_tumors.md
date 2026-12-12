# Priority 4 — Procedural tumors and augmentation utility

Work in /mnt/scratch/user/chrsong/mp-factory. Read AGENTS.md and the Priority 1 patient ledger first. Keep three separate conclusions for simulator integrity, realism and benefit on real cases. Preserve historical artifacts. Keep the original 1,990 lesions quarantined even where a worker CSV matches a saved mask. Only two rows cleared all recorded checks. See docs/CLOSEOUT_STATUS.md lines 119–122.

## 1. Reconcile the current state

Run these lightweight checks on login. Inspect newer jobs as well. If accounting expired, mark the state unknown. Review the actual pilot evidence before reusing any result.

```bash
git status --short
git rev-parse HEAD
squeue -u "$USER"
sacct -j 3594697,3594698,3594699,3594700,3594702 --format=JobID,State,ExitCode,Elapsed
ls -ld results/project10/tumor_replacement/*
cat code/slurm_scripts/{produce_replacement_hosts_pilot_v4,run_replacement_tumor_pilot_v4,verify_replacement_tumor_pilot_v4}.sbatch
```

These scripts have fixed V4 paths. Use them as templates for new parameterized Slurm runners. Do not resubmit them unchanged. Use fresh directories for each attempt. Put all computation, hashing, imports, tests and verification on Slurm. Retain GPU host production and CPU generation and verification with the project partitions and QoS. Use afterok within each reviewed stage. Report IDs, dependencies, output and log paths without polling.

## 2. Repair the cohort gate before scaling

Implement and test these changes first. Commit code and tests only. Freeze that revision before regenerating the pilot.

- Derive a source audit from the ledger training patients only. Reconcile subject, pair, source CT, hashes, crop grid and exclusions to the exact locked split. Preserve all rejected candidates in a flow table. Adapt code/project10/kinetics/audit_replacement_inputs.py as needed. Legacy label numbers cannot certify organ identity. Check native binary host masks against source CT geometry and independently review overlays.
- Integrate code/project10/kinetics/cohort_pilot_lineage.py's validate_pilot_for_cohort into code/project10/kinetics/replacement_tumors.py. Replace whole-list hash equality with checked subset membership. Bind both inventory hashes, selected host mask hashes, seed, settings, software, weights and verifier to the new config. Recheck at verification and release. If generator or inputs change, repeat the pilot.
- In code/project10/evaluation/verify_replacement_tumors.py reconstruct all expected pair/type outcomes from audited eligibility and mode. Require every eligible cohort combination generated exactly once. Reject unknown status, unjustified exclusion, identity drift, missing subtype, duplicates, nonfinite values, geometry or host errors and inconsistent HU. Record all failures. Keep all four subtype controls. Test a valid subset, changed host, changed split, invalid exclusion and a four-row pilot presented as a cohort. Run code/slurm_scripts/run_pytest.sbatch after inspecting its arguments and test discovery.

## 3. Run and review in stages

Use separate prompts for 3A pilot and 3B full cohort. Use the following existing CLI forms **inside the new batch scripts** after activating the environment. Export K=code/project10/kinetics and E=code/project10/evaluation. Define ROOT as a fresh absolute run directory, AUDIT as the reconciled prior-format source audit and OVERLAY as the verified dependency overlay. Create ROOT only. For host jobs prepend OVERLAY to PYTHONPATH as in V4. For all jobs include the repository and code directory. Set N to the exact number of audited source rows for full production. The host script takes the first N audited records, so freeze ordering and establish pilot coverage before selection.

```bash
# GPU pilot host job
python -u "$K/produce_host_masks.py" --previous-audit "$AUDIT" --out "$ROOT/pilot_hosts" --count 2 --overlay "$OVERLAY"
# CPU pilot job
python -u "$K/replacement_tumors.py" --mode pilot --input-audit "$ROOT/pilot_hosts" --out "$ROOT/pilot" --seed 42
# CPU pilot verification job
python -u "$E/verify_replacement_tumors.py" --cohort "$ROOT/pilot" --out "$ROOT/pilot_check/summary.json"
```

Stop for independent review of all four types, attempts, masks over CT, containment, physical volume, HU trajectories, producer records and negative controls. Report unique patients. Four lesions may share the same patient. If insufficient host coverage, document selection and repeat with a larger prespecified pilot. Only after review and a passing gate run the next three jobs.

```bash
python -u "$K/produce_host_masks.py" --previous-audit "$AUDIT" --out "$ROOT/cohort_hosts" --count "$N" --overlay "$OVERLAY"
python -u "$K/replacement_tumors.py" --mode cohort --input-audit "$ROOT/cohort_hosts" --pilot-evidence "$ROOT/pilot_check/summary.json" --out "$ROOT/cohort" --seed 42
python -u "$E/verify_replacement_tumors.py" --cohort "$ROOT/cohort" --out "$ROOT/cohort_check/summary.json"
```

Accept procedural integrity only with complete denominators, zero discrepancies, all controls passing and independent evidence review. Archive config.json, candidates.jsonl, attempts.json, host records, summary.json, lesions.csv, overlays, hashes and Slurm accounting under controlled storage. Keep patient data out of Git.

## 4. Evaluate realism and utility separately

The current generator inserts small ellipsoids into one NCCT crop and verification requires identical tissue outside the lesion across phases. This measures programmed lesion changes. For realism, implement a separate version with aligned phase-specific backgrounds and matching phase references. Freeze registration QC, lesion-to-host contrast, size, shape, texture, timing and boundary endpoints by subtype. Prespecify equivalence margins with reviewers before analysis. Compare against independent real lesions with blinded randomized review, reader agreement and patient-cluster intervals. Report missing phases and rejected cases. Without real references or readers mark realism unassessed.

For utility, repair code/project10/evaluation/benchmark_lesion_augmentation_utility.py before use. Build a measured-feature CSV exporter for paired generic and phase-aware variants sharing host, lesion geometry and label. The current attempts JSON is insufficient. Enforce distinct syn_type arms, identical sample budgets and class mix, locked features, complete parent/background identities and zero overlap with held-out real patients. Use the locked ledger split instead of the random shuffle. Restrict this task to hepatic HCC/metastasis versus hemangioma. Require both classes and prespecified sample adequacy. Test missing IDs, identical arms, single-class inputs and a seed-offset example. Compute mean within-seed AUROC differences in each patient-cluster bootstrap and paired permutation draw. Fail completion on invalid inference.

Use this existing CLI inside Slurm after those changes, wiring in the ledger through the revised implementation. REAL and SYN must be verified CSVs. Never use the historical default manifest.

```bash
python -u "$E/benchmark_lesion_augmentation_utility.py" --real_data_csv "$REAL" --synthetic_manifest "$SYN" --out_json "$ROOT/utility.json" --out_predictions_csv "$ROOT/predictions.csv" --n_boot 2000 --n_perm 2000 --seed 42
```

Report phase-aware versus generic as primary, versus real-only as secondary. Include patient and lesion counts, exclusions, predictions, seed-specific scores, paired differences and 95% intervals. Claim incremental benefit only if the primary interval clears the prespecified meaningful improvement threshold. With missing data report DATA_UNAVAILABLE. This feature classifier cannot demonstrate improved image segmentation or residual synthesis. The closeout launcher currently makes tumor verification a scheduling prerequisite for residual training. Keep that dependency distinct from actual model inputs.
