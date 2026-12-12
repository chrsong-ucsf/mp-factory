# Priority 1 · Establish which data each study can use

HPC Codex prompt. Apply the shared rules in [README](README.md). Complete one evidence checkpoint per invocation. Begin with 1A. These are implementation instructions. The ledger and branch decisions below are proposed outputs.

## 1A · Inventory before changing anything

Run these lightweight checks on CHPC. Check the transfer revision against the Git handoff first.

```bash
cd /mnt/scratch/user/chrsong/mp-factory || exit 1
git status --short --branch
git log -3 --oneline
squeue --me -o "%.20i %.30j %.12T %.30R"
sacct -S 2026-12-11 -j 3582791,3582793,3582795,3590431,3590469,3594697,3594698,3594699,3594700,3594702 --format=JobID,State,ExitCode,Elapsed
ls -ld results/closeout/smoke_20261211c results/project10/manifests results/project10/tumor_replacement results/totalseg_gi_masks results/totalseg_gi_masks_bdmap JHU_data_radiologist_corrected
```

If accounting expired, mark it unknown and inspect the corresponding saved logs and evidence. Read docs/CLOSEOUT_STATUS.md lines 90–94 and 119–139 as historical leads. Reconcile job IDs, run configs, code revisions and files. Identify other writers before editing. Inventory versioned overlays, mounts, storage limits, checkpoint paths, teacher manifests, historical fold assignments and which smoke results informed decisions. Capture the V4 verifier outcome for priority 4 without regenerating lesions. If a path is absent, trace it using the run configuration. No broad filesystem search on the login node.

Return a table of located, missing, conflicting and unverified sources, plus next actions per branch. No submissions or modifications in 1A. A missing branch must not block independent diagnostics.

## 1B · Build a versioned identity and exposure ledger

Implement a new audit command and Slurm runner with explicit source paths, fresh output root and dry run. Reuse input hashing, collision checks and crop QA from code/project10/training/build_audited_manifest.py. Keep original files read-only. Add small synthetic tests under tests/ and commit source before submission. Under the run root write these restricted artifacts.

| File | Required contents |
|---|---|
| identity.csv | Canonical patient key from trusted source mapping, dataset alias, session, acquisition, scan, phase, pair, source/target hashes, split, inclusion and reason |
| exposure.csv | Model, weights hash, parent weights hash, teacher, training/validation membership by patient, source proof and unknowns |
| masks.csv | Scan and image hash, producer version/task/weights, label dictionary digest, geometry, support, per-class counts, mask digest |
| registration.csv | Pair, discovery record, session proof, registration version/status, transforms, support, spatial QA and review decision |
| references.csv | CT, annotation hash, reviewed organs, direct/propagated status, source scan, alignment and eligibility |
| decisions.json | Revision, input hashes, totals and exclusions by patient/phase, immutable split digest, branch decisions, limitations and required follow-up |

Use the same canonical key across projects when identity is known. Quarantine unresolved aliases. Never infer independence from different filenames. Reconcile the verified same-session discovery CSV named in code/slurm_scripts/run_p10_registration_array.sbatch with each worker log and merged registration_log.csv. Preserve rejected, duplicated and missing pairs explicitly. The archived 1,545 pairs are a separate population. Require session evidence beyond calendar date, phase order, valid transforms and support. Keep the historical hash buckets for comparable residual analyses where justified. Do not move patients to improve results. Record prior test exposure and reserve a fresh confirmatory cohort if needed. Require zero cross-split patient, acquisition or duplicate image overlap, including derivatives. All downstream consumers must read the frozen assignment, including after exclusions.

Test alias collisions, duplicate scans under different names, parent leakage, unknown exposure, reused targets, missing sessions, conflicting phases, changed files and one clean control. Fail closed for the affected claim. Submit tests and then read-only inventory under Slurm. Return job receipts. Review results before 1C.

## 1C · Resolve anatomy and reference failures

1. For the archived Phase 3 cohort, reproduce the 1,632 scan categories and join the 34 accepted IDs to actual saved masks if available. Trace counts for classes 0–4 and ignored voxels at raw predictions, remap, resampling, support, voting, thresholding, autolabel and sampled patch. Identify the first stage losing each organ. Compare against raw CT and verified labels on a stratified sample including rejected, single-organ and empty cases. If only CSVs survive, state the limit and reproduce on an isolated pilot. Do not infer actual training from category.
2. Verify each mask producer, task and dictionary against producer evidence. Check total, total_v1 and GI conventions in code/project10/datasets/multiphase_paired_dataset.py. Require explicit support for valid background. Test wrong dictionary with surviving stomach, permuted axes, unsupported padding, empty masks and identical partial votes. If lineage is missing, regenerate only affected inputs into a new directory with pinned producer, weights and image hashes. Inspect a small pilot before scaling. Rerun dependent QA on new hashes.
3. Review source, target and warped overlays with landmarks, organ boundaries, displacement and support. Stratify by phase and include failed registrations and the ten previously excluded pairs. Predefine anatomical acceptance criteria with a qualified reviewer before inspecting outcomes. Record pending reviews honestly. Require full 128³ support for the current residual protocol. Keep provisional registrations separate. Report selection differences.
4. Adapt code/slurm_scripts/search_jhu_inputs.sbatch to a fresh output directory. Its dated output and hardcoded list are insufficient. Derive missing CTs from code/evaluation/p9_closeout.py and annotation metadata. Search only approved mounted sources under Slurm. Match acquisition identity, affine, orientation, laterality and landmarks against corrected NRRDs. Do not treat propagated phases as independent direct labels. If unavailable, specify the missing acquisitions privately and propose an approved independent annotation cohort with predefined organ review and adjudication. Do not obtain external data or contact anyone.

## 1D · Freeze eligibility separately

Reconcile every input to one final disposition. Verify all referenced hashes afresh via Slurm. Publish a restricted manifest and aggregate receipt per branch. Use READY, DEVELOPMENT_ONLY or BLOCKED with evidence and remaining blockers. READY means eligible for the specified next experiment, never proof of efficacy.

- Residual requires patient-disjoint usable splits, verified masks and registration, portal validation and evaluation coverage. Prior test-guided tuning restricts claims to development.
- Diffusion comparison additionally requires disjoint, checkpoint-bound autoencoder and diffusion exposure. Otherwise omit diffusion.
- Segmentation ranking requires matched direct references, adequate independent patient coverage for the prespecified precision and complete parent/teacher exposure. One case allows descriptive review only.
- Lesion work requires verified training-only host sources and an independently reviewed pilot before scaling. Utility requires a separate real holdout.

Record counts against the historical 138 → 128 and 92/19/17 pairs from 47/10/7 patients. Explain differences without forcing those totals. If an upstream correction changes a digest, invalidate affected descendants and issue a new run ID. Hand off the ledger location, digest and branch decisions to priority 2.
