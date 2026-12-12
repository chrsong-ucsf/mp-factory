# CHPC research recovery · Git and Codex handoff

Start from the [independent audit](../INDEPENDENT_RESEARCH_AUDIT_2026-12-12.md) of 8e99af6. This is a plan. The new ledger, fixes, experiments and release checks still require implementation and evidence on CHPC. The existing [closeout runbook](../CHPC_CLOSEOUT.md) covers a joint workflow and cannot yet execute this entire plan.

## Transfer and first prompt

Transfer the committed audit and this directory through the approved Git workflow. Record the full transfer tip from the sending checkout. On CHPC check for active jobs using the checkout and preserve any changes before integrating. Use a clean branch with the data mounted. Never switch an active worker's checkout. For an ordinary Git transfer, fetch the approved branch and verify that the intended tip is present. Fast-forward only a clean, idle, compatible checkout. For the optional incremental bundle, the receiver needs 8e99af6 and its history. Run the following on the receiver with BUNDLE set to its local path.

```bash
git bundle verify "$BUNDLE" &&
git fetch "$BUNDLE" refs/heads/main &&
git log --oneline -3 FETCH_HEAD
```

Fetching does not update the working tree. Compare FETCH_HEAD to the supplied transfer tip. If clean, idle and on the intended branch, use `git merge --ff-only FETCH_HEAD`. On divergence stop integration, preserve both histories and report the conflict. Verify `git merge-base --is-ancestor "$TRANSFER_TIP" HEAD` with TRANSFER_TIP set to the supplied commit. Keep patient-level evidence on CHPC.

**Paste this into Codex on CHPC after transfer.**

```text
Read AGENTS.md, docs/hpc_handoff/README.md and docs/hpc_handoff/01_data.md. Execute only Priority 1A in the CHPC checkout. Verify the transfer revision, live scheduler, existing evidence, competing writers and missing inputs. This is a read-only inventory. No submissions, edits, heavy login-node operations or remote connections. Return the aggregate handoff receipt and the exact next prompt for 1B. Do not include patient identifiers.
```

## Sequence and boundaries

| Order | HPC prompt file | Decision before proceeding |
|---|---|---|
| 1 | [Data and identity](01_data.md) | Inventory → implement and test ledger → diagnose class loss and alignment → freeze branch eligibility |
| 2 | [Residual synthesis](02_residual.md) | Standalone launcher and tests → validation smoke → protocol lock → full residual run → paired evaluation → optional diffusion |
| 3 | [Segmentation](03_segmentation.md) | Repair supervision → verify matched development cases → retrain if needed → independent comparison |
| 4 | [Tumors](04_tumors.md) | Repair lineage → pilot and review → cohort → separate realism and utility studies |
| 5 | Final audit below | Assess each claim and combined release independently |

Proceed in order. A blocked study does not prohibit work on the next eligible study. Return to the earlier study when evidence arrives. Never infer permission to run later stages from an earlier prompt. If the residual study uses a frozen segmenter later found faulty, revisit affected endpoints and rerun any selection that depended on it. Keep the primary HU comparison independent of that scorer.

**Reusable continuation prompt.** Replace the bracketed fields or use the exact prompt returned by the last session.

```text
Read AGENTS.md and docs/hpc_handoff/README.md. Resume [file and numbered step] from this receipt [paste aggregate receipt]. Verify the code revision, ledger digest, prior stage evidence and scheduler state before acting. Complete the indicated step only, including its scoped implementation, tests and Slurm submissions when authorized by this prompt. Stop at the next evidence review, any missing prerequisite or a pending job. Preserve partial results, return the updated receipt and write the next self-contained Codex prompt. Do not advance to full training, held-out evaluation, cohort scale-up or release unless this prompt explicitly names that action.
```

## Shared execution rules for every prompt

- Work only in the CHPC checkout. Read actual scripts and arguments at HEAD. Examples are templates. Implement missing flags and safeguards before use. Resolve relative paths from the repository root. Inspect job resources, dependencies and all output collisions. Keep original cluster defaults unless a branch requires isolated paths.
- Commit only reviewed code, tests and aggregate documentation. Freeze HEAD before submission. Keep new runs in fresh, access-controlled directories under results/ with unique IDs. Record environment, config, input hashes and job graph. Never transfer logs, raw data, masks, checkpoints, patient rows, identifying paths or credentials via Git or chat.
- Run every workload, verification and test through Slurm. Use CPU community,community_short,cpu with hpc_core or GPU gpu with gpu QoS and one GPU, without node pinning. Check actual limits and create logs/ before submission. Use dry runs, explicit afterok dependencies and semantic evidence checks. Never poll on timers. Return IDs and log paths after submission. On resume check squeue, sacct including array tasks, exit codes, logs and output completeness. Missing evidence stays unknown.
- On failure, preserve artifacts and block descendants. Never cancel unrelated jobs, alter live inputs, weaken checks or silently drop cases. Resume only with matching revision, environment, config and input hashes. Otherwise start a new run. Do not manufacture expert approval, clinical thresholds, annotations or data access. Record external dependencies and the work still possible.
- Treat all numerical study settings as proposed until frozen. Select primary endpoints, margins, sample adequacy, multiplicity handling and missing-data rules using development evidence before test access. Report inconclusive and negative findings. Retain the historical comparison separately.

## Aggregate receipt to return after each step

```text
Priority / step / date / run ID
Transfer revision / current revision / implementation commits
Decision (READY, DEVELOPMENT_ONLY, BLOCKED or PENDING) and exact scope
Ledger and protocol digests / nonidentifying evidence locations
Changed files / test commands / pass, fail, skipped and unrun counts
Slurm IDs / dependencies / states / exit codes / log locations
Input, excluded, retained and evaluated patient and scan counts by phase
Checks passed / failed / unknown / evidence still required
Next permitted action and exact continuation prompt
```

## Final audit prompt

```text
Read the audit, all four HPC handoffs and their aggregate receipts. Reconcile the current Git revision and each run's evidence on CHPC. Implement and test independent release checks through Slurm. Recompute all manuscript estimates from patient-level rows, compare with summaries and verify hashes, model exposure, splits, support, failure denominators, coverage by stress condition and organ, and expert review. Reject a stress table with only one valid row or only baseline coverage. Report empty baseline organs and failed predictions. Require prespecified coverage per condition. Confirm the joint report uses the exact selected checkpoint and protocol. The existing closeout.py and code/manuscript/closeout_report.py assume a composite checkpoint and the joint workflow requires verified tumors. Never substitute the standalone HU checkpoint silently or bypass those dependencies. Version the report and verifier for the locked study or publish a separate internal study report. Test tampered inputs, mismatched metrics, missing methods, smoke artifacts and incomplete cohorts. A scheduler success alone is insufficient. Return a claim-by-claim table of supported, exploratory, contradicted and unresolved findings with evidence locations and remaining actions. Preserve the historical Showcase label. Do not publish externally.
```
