# Projects 9A and 10 | Smoke run findings and next experiments

Chris Song · December 11, 2026

**Slurm cancelled the release after the tumor audit failed.** Only 2 of 1,990 manifest rows passed. I’m holding the lesion results out of research conclusions until I can reconcile the saved masks with their generation records and host anatomy. The smoke run exercised the residual model pipeline for one epoch. It provides no estimate of final model quality.

## What we learned

| Stage | Observed result | Implication |
|---|---|---|
| Preflight and regression tests | 230 tests passed | The tested code paths passed, but the saved lesion data failed verification. |
| Project 10 input review | 128 of 138 pairs retained (92.8%). Ten had insufficient crop support or unusable GI conditioning. | Review exclusions by phase and patient before fixing the evaluation cohort. Pair counts do not give patient counts. |
| Project 9A matched JHU comparison | One eligible scan from one patient. Ten scans lacked CTs. | We can review one case, but cannot rank models across patients. |
| Residual synthesis | One epoch of training, evaluation and stress testing completed. Diffusion was absent. | We verified that the stages ran together. No comparison with diffusion is available. |
| Tumor audit | 1,301 rows failed the voxel-count or volume check and 687 failed the host check. Two passed. | The failure categories identify where checks stopped. We still need to determine why. |

For the selected JHU case, the Phase 2 manifests matched the checkpoint weights and recorded no training or validation overlap. Phase 1 training overlap remains unknown. This limits any comparison of training stages even for that case.

Separately, job `3580951` completed 19 of 30 epochs and timed out during epoch 20 validation. Its checkpoint and log are useful for estimating runtime. Its older split cannot answer the new held-out research question.

## Next steps in priority order

### 1. Diagnose the failed tumor audit before regenerating data

Preserve the original manifest, masks, phase images, host masks, job logs and failure summary. Start with both passing rows and examples from each failure group across lesion types. Then run the following checks independently over the full inventory through Slurm.

- **Reconcile counts and geometry.** Join each row to its saved mask by pair and subtype. Record the declared and observed foreground counts, shape, affine, voxel size and recomputed physical volume. Check file hashes and generation records for mismatched versions or reused filenames. The current audit rejects invalid computed volume or a count mismatch. It records the difference from the declared volume separately.
- **Separate missing anatomy from failed containment.** Record which liver or pancreas mask was selected, its label convention and alignment to the lesion. Distinguish absent files, unusable labels, incompatible grids and lesions extending outside a verified host. Measure the fraction outside and inspect overlays before attributing failures to placement.
- **Check the saved phases.** Verify geometry and lesion intensity against the manifest for every readable case. The [audit](../code/project10/evaluation/audit_closeout_tumors.py) stops at the first error, so all 1,301 early failures still need host and phase checks. Multiple defects may coexist.

**Deliverable:** a row-level discrepancy table, counts of overlapping failures, example overlays and a documented cause for each confirmed failure pattern. Compare with the [generator](../code/project10/kinetics/generate_multiphase_tumors.py) before deciding whether to repair file selection, recover matching artifacts or regenerate affected cases. Preserve original records and add regression tests for reproduced defects.

### 2. Restore the JHU comparison in parallel

Trace the ten missing CTs through the approved data roots and scan-to-phase mapping. Document unavailable scans and request access to unresolved source volumes. For recovered cases, verify image alignment and reviewed organs, then rerun all models on identical scans. Separate direct annotations from labels transferred across phases and check Phase 1 training membership against checkpoint records.

**Deliverable:** a patient-by-scan coverage table with exclusions and overlap status, plus paired per-organ Dice and boundary distances for eligible cases. If coverage remains one patient, present a case review only.

### 3. Repeat the smoke run, then run the full residual experiment

Use a fresh run ID for changed inputs, code or settings. Follow the [CHPC runbook](CHPC_CLOSEOUT.md) and require all submitted lesion rows to verify, all supported subtypes to be present and synthetic controls to pass. Check the release job, artifact hashes and `release.done.json` before reporting a successful smoke release.

For the full run, freeze and verify patient-disjoint training, validation and test sets. Use the older job’s epoch and validation timings to budget Slurm time with checkpoint recovery. Train on the new split, select the checkpoint using validation data and evaluate on the reserved test patients. Compare with unchanged noncontrast CT and a training-derived phase intensity adjustment. Report patient counts, paired tissue error, regional enhancement bias and anatomy preservation by phase. Treat stress Dice as consistency under perturbation. Add diffusion only after verifying matched inputs and training exposure.

**Decision for our next meeting:** Can we recover the ten missing JHU CTs from an approved source, or should we arrange another directly annotated cohort while the tumor audit is being resolved?

## Evidence

Run outcomes come from the reported smoke-run summary associated with `CLOSEOUT_STATUS.md` at `105ebf1`. That revision was unavailable in the reviewed checkout and on fetched origin/main. The diagnostic plan uses the audit and runbook at `29fa91e`. The earlier historical model scores and lesion averages are excluded from this update.
