# Priority 1D entry assessment — 2026-12-15

**Decision: BLOCKED.** This is an entry assessment, not a frozen eligibility decision or authorization for downstream experiments. The Priority 1C evidence in [its receipt](priority1c_receipt_20261215.md) remains provisional. Individual input dispositions, fresh hash verification through Slurm, and restricted branch manifests are required before an eligibility freeze.

The checkout was clean at revision `e77cf049e9b11c06e89c3017fa6e029778629af9` during this assessment. The scheduler check failed because the execution sandbox denied the Slurm socket; current jobs and competing writers are therefore unknown. No job was submitted and no verification workload was run. `ledger_chpc_v1.json` is a source configuration, not a frozen eligibility manifest; a final ledger digest and protocol digest have not been established here.

| Branch | Entry assessment | Evidence still required |
|---|---|---|
| Residual synthesis | BLOCKED | Authenticated patient and session identity, patient-disjoint usable splits, producer-verified masks, prospective anatomical registration review, full required support, and portal validation and evaluation coverage. Prior test-guided tuning restricts affected claims to development. |
| Diffusion comparison | BLOCKED | Residual prerequisites and disjoint exposure evidence bound to the actual autoencoder and diffusion checkpoints. Omit this comparison if that evidence remains unavailable. |
| Segmentation ranking | BLOCKED | Matched direct references, adequate independent patient coverage for prespecified precision, and complete parent and teacher exposure. A single matched case permits descriptive review only. |
| Lesion scaling | BLOCKED | Verified training-only host sources and an independently reviewed pilot. Utility additionally requires a separate real holdout. |

The prior receipt reports 268 discovered pairs, 206 worker/merge records, 138 current records and 128 retained records. The 68 omissions from 206 to 138 and the ten later exclusions are not reconciled to a verified final cohort. Historical figures of 92/19/17 pairs from 47/10/7 patients are comparison targets, not newly verified eligible counts; phase-level and current eligible patient counts remain unknown. The prior receipt documents the limitations and evidence requests in detail.

Before resuming 1D, authenticate the crosswalk and historical subset provenance, establish mask producer and dictionary lineage, obtain prospective reviewer criteria and the required reviews, resolve reference and exposure gaps, and reconcile every input. Check the live scheduler and competing writers, then verify all referenced hashes afresh through Slurm. If evidence supports a freeze, publish restricted manifests and aggregate branch receipts with counts, digests and explicit decisions. If an upstream digest changes, invalidate affected descendants and use a new run ID. Do not advance downstream on the basis of this assessment.

**Continuation prompt:** Read `AGENTS.md`, `docs/hpc_handoff/README.md`, `docs/hpc_handoff/01_data.md`, the Priority 1C receipt and this entry assessment. Recheck the revision, scheduler, competing writers and newly supplied restricted evidence. Resume Priority 1D only to the extent its prerequisites are met; reconcile inputs, verify referenced hashes through Slurm, and record branch decisions without inferring missing evidence. Stop at pending jobs or unresolved prerequisites. Return an aggregate receipt without patient identifiers.

## Superseding entry assessment after targeted 1C closure

Priority 2 residual synthesis now has a **DEVELOPMENT_ONLY** cohort. Its
immutable restricted manifest contains 87 pairs across 48 candidate
identity clusters, split 61/16/10 pairs across 37/8/3 clusters. Portal-venous
coverage is 52/13/9 pairs. The cohort passed the automated registration,
anatomy, foreground crop and cross-split content checks documented in the
[latest Priority 1C receipt](priority1c_receipt_20261215.md). Authenticated
identity and anatomical sign-off are pending for confirmatory use.

| Other branch | Disposition |
|---|---|
| Historical Stage 2 diffusion comparison | OMITTED / QUARANTINED |
| Historical Phase 3 ensemble masks | QUARANTINED |
| JHU external benchmark | One SINGLE_CASE_VERIFICATION_PENDING_REVIEW and ten BLOCKED_MISSING_CT |
| Lesion eligibility | BLOCKED |

The manifest and checksum index are in the protected CHPC evidence
directory identified in the Priority 1C receipt. This assessment at 1D
records the development freeze and remaining gates.
