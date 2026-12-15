# Priority 1C aggregate evidence receipt — 2026-12-15

**Decision: BLOCKED for eligibility.** These diagnostics do not freeze a cohort, establish clinical acceptance, or authorize Priority 1D. Patient-level evidence remains in restricted cluster storage. The counts below describe the particular historical inputs inspected, not independent patients unless stated.

## Registration and identity

- Job 3678948 matched 11 source hashes; 3678969 found no field differences across the 206-, 138-, and 128-record overlaps.
- The verified discovery file contains 268 pairs. Job 3679142 joined all 268 to metadata with the same patient and accession. The authority of that metadata and its binding to the historical run remain unknown; accession alone is not independent session proof.
- Of 268 discovered pairs, 206 appear in worker records and 62 do not. The missing records map equally to workers 0 and 1. Both workers in array 3098727 ran out of memory after recording three records each and starting a fourth. The other six workers completed. The original merge job 3098728 succeeded and reported 206 rows, including 204 provisional passes and two failures; the 206-row backup matches all worker keys.
- The current registration file contains 138 of those 206 records. Its 68 omissions comprise 66 provisional passes and two failures. The original 206-row merge and a later 202-row backup are distinct from the current file. The command and reason for narrowing to 138 are not established. Job 3679176 found neither convention-named warped images, support masks nor displacement fields for the two failures.
- Job 3679140 found registered images, support masks and displacement fields for all 66 omitted provisional records. Job 3679162 found readable source, registered and support headers with matching shapes and affines within 0.001, and existing rigid and affine transform files for all 66. These checks do not establish transform correctness, full crop support or anatomical acceptance. Job 3679156 found files for all 138 current records, including the ten later excluded.
- For the ten excluded pairs, job 3679120 found full support in the current inspection and empty mapped GI conditioning; historical input hashes for those exclusions are unavailable, so a changed input or other historical explanation remains possible. Of 128 retained records, job 3679194 matched all 128 mask hashes but established no producer or schema provenance.

## Archived segmentation and label lineage

- Job 3679011 reproduced 1,598 rejected and 34 weak cases. The saved masks for the 34 weak cases, per model and consensus, contained only classes 0 and 3. Thirty-one autolabels were present, 27 containing class 3. These categories do not prove training exposure.
- Jobs 3679217 and 3679240 traced six strata, including one empty consensus case with class 3 in a Swin prediction. Historical input binding remains unknown, so these observations do not establish the first loss stage for the full cohort.
- Synthetic controls in job 3679173 demonstrated that a wrong label schema and a single-organ case can produce a CLEAN classification. Producer, task and dictionary lineage require independent verification before mask eligibility can be determined.

## Reference coverage and review

- JHU search job 3678593 identified 11 annotation records, six direct, with one CT candidate and ten without candidates. Three approved roots were available and one was unavailable; no traversal gaps were reported within the available roots. Acquisition identity, geometry and anatomical matching for the candidate remain pending. Propagated annotations are not independent direct labels.
- No qualified anatomical review or prespecified acceptance criteria are established by these jobs. Registration overlays, landmarks, boundaries, displacement and support require review, including failures and excluded pairs. Present outputs are provisional; file and header checks do not replace that review.

## Next evidence checkpoint

Preserve source artifacts and job logs. A data steward must authenticate a versioned patient and session crosswalk and investigate the unavailable reference root and provenance of the 138-record subset. Trace the producer-bound label dictionary and historical run and patch provenance. A qualified abdominal reviewer must approve prospective acceptance criteria before examining registration outcomes; record individual reviews in restricted evidence. This inventory describes current data only. Do not freeze branch eligibility until the remaining Priority 1C evidence is reconciled and Priority 1D is explicitly authorized.

## Evidence recheck and intake

The workspace was clean at revision `41def4c` when rechecked on 2026-12-15. A Slurm queue check showed no active user jobs, and a limited search found no newer result files resolving these blockers. This recheck does not establish that all possible evidence has been located.

- **Data steward:** provide a versioned, authenticated patient and session crosswalk, with source authority and a binding to the historical pair inputs; document the selection command or decision and input/output provenance for the 138-record subset. Investigate access to the unavailable approved reference root and retain acquisition identifiers and any findings in restricted evidence.
- **Segmentation producer or run owner:** provide producer version, task, weights and label dictionary bound to each relevant mask and source image by immutable identifiers or hashes, plus historical run and patch provenance where available. Missing lineage remains unknown; matching mask hashes alone cannot establish the dictionary.
- **Qualified abdominal reviewer:** approve prospective anatomical acceptance criteria before viewing registration outcomes, then assess phase-stratified source, target and warped overlays, landmarks, boundaries, displacement and support, including failed and excluded pairs. For the reference candidate, assess acquisition identity, geometry and anatomical alignment against the annotation. Record qualifications, criteria, decisions and supporting evidence in restricted storage.

These are evidence requests, not completed attestations or reviews. Eligibility remains blocked pending reconciliation; no Priority 1D work is authorized by this receipt.

## Priority 1C follow-up

**Priority 1D entry remains BLOCKED.** The follow-up used the CHPC checkout at
`4240738` and read-only Slurm CPU diagnostics. Restricted rows, tool scripts,
logs and machine-readable results are in
`results/provenance_ledger/priority1c_followup_20261215/` (owner-only access).
The live user queue was empty before submission. The geometry screen below
applies existing technical thresholds. Qualified anatomical review remains
pending.

### Registration subset provenance

The original Slurm merge, job `3098728`, reported 206 rows. Job `3427731`
wrote the current 138-row file from a 202-row input, copied before the write to
`registration_log.csv.audit_bak2`. The inline Python payload survives in
`logs/audit_p10_csv_3427731.err` and matches the payload later preserved in
`code/slurm_scripts/audit_p10_csv.sh` at commit
`c7389243c57eb047bdfc4c0efc9864091fc8642c`. The job ran on December 5,
before that commit. Accounting records exit `135:0` after the stdout sentinel
reported a successful write. Removing the 64 logged zero-based indices from
the 202-row backup reproduces all 138 current rows, in order and field for
field. The 138 rows also match their original merge records.

| Disposition | Rows | Evidence |
|---|---:|---|
| Physical target overlap below loader minimum | 27 | Job 3427731, exact input index and error |
| Incomplete target crop support | 28 | Job 3427731, exact input index and error |
| Loader reported zero mask overlap | 2 | Job 3427731, exact input index and error |
| Loader reported empty mapped GI | 7 | Job 3427731, exact input index and error |
| Earlier provisional omissions with same logged missing source mask | 2 | Both provisional pairs sharing that source disappear before the 202-row backup. Job 3416638 loaded 204 and reported the missing mask. Job 3416748 then loaded 202. The earlier edit command is unavailable. Slurm accounting around the 10:16 backup timestamp shows no dedicated edit job. |
| Earlier registration failures | 2 | Original merge status and worker errors |
| **Total omitted** | **68** | **66 provisional passes and 2 failures** |

The per-row replay and the contemporaneous missing-mask join are in
`historical_filter_replay.json` and `early_rejections_and_mounts.json`.
These record historical exclusions separately from current technical results.

### Mask dictionaries and archived Phase 3

All ten current smoke-exclusion masks have embedded label tables matching the
installed TotalSegmentator `total` table, and their hashes match the prior
Priority 1C inspection. Each contains at least one of the configured
`total` GI IDs in the raw NIfTI. Presence was stomach ID 6 in 5 masks,
duodenum ID 19 in 1, small bowel ID 18 in 9 and colon ID 20 in 8. The
`total_v1` query of 6/56/55/57 finds one or more numeric hits in 5 masks.
The project GI query of 1/2/3/4 finds hits in 3. The embedded dictionaries
establish the meaning of those integers for the current files.

The candidate producer `run_totalseg_gi_array.py` writes multilabel
`_gi_mask.nii.gz` with `fast=True` and the API default task. The installed
TotalSegmentator 2.16.0 API selects task 297 for fast `total`. Its cached
checkpoint SHA-256 is
`1e38e40356adc2706a662e365405a97f862d62a7da65f6bf81d025aee1b979ac`.
The current mask headers establish the schema. The run-specific producer
version, exact weights and source image hashes at write time lack a
per-mask historical binding.

Phase 3 ensemble job `2766319` records MedNeXt and Swin-UNETR as its two
voters. The saved prediction logs report MedNeXt fold 2 and Swin-UNETR fold 0.
Their current checkpoint hashes are
`11adfc5db41ab4f45eb83bc4e87ed2b97852e611f1d9b35e36f8f3824057a441` and
`dae581082787f441e3ddbf52497d44b9c474ba7273b480bce3a56c7822f54f1e`.
These are current file hashes for the logged paths. The historical ensembled
checkpoint bytes and probability and patch inputs lack an immutable binding.

| Saved stage | Masks read | Stomach 1 | Duodenum 2 | Small bowel 3 | Colon 4 |
|---|---:|---:|---:|---:|---:|
| MedNeXt prediction | 1,632 | 2 | 117 | 1,011 | 341 |
| Swin-UNETR prediction | 1,632 | 57 | 26 | 1,070 | 91 |
| Consensus | 1,632 | 2 | 25 | 720 | 53 |
| Autolabel | 462 | 0 | 1 | 147 | 2 |

All 903 archived zero-component records have background-only consensus
NIfTIs. For 405, both saved predictions are already empty. The other 498
have a GI class in at least one saved prediction and lose the remaining GI
signal by the saved consensus stage. Current remapping, geometry, support
and probability voting are distinct operations in that interval. Exact
historical attribution among those operations is pending. The 34 eligible
archive rows marked weak have only labels 0 and 3 in each prediction and
consensus. The other organs are already absent at the earliest saved
prediction stage. Of 31 saved autolabels for those 34, 27 preserve class 3 and
all 31 include 255 ignore. No original combined coarse mask was found at
the inspected convention path. These files establish the observable loss
intervals. Training-patch exposure and clinical causes remain unknown.

### Phase 3 diagnostic vote replay

Job `3683378` selected the two smallest persisted inputs in each of three
predefined strata. In the six-case current-code replay, all twelve
probability archives required hard-mask fallback because their shapes
differed from the native prediction grids and they carried no affine.
Both selected background-only prediction cases replayed to the exact
saved background. Both selected cases with GI in the aligned predictions
also replayed to the exact empty saved consensus. The two weak cases
preserved small bowel in the replay, with foreground voxel counts
different from the saved consensus. This reproduces one mechanism for
empty votes where foreground survives alignment. Historical probability
geometry and original-run bindings remain unresolved.

### Patient/session and checkpoint exposure

All 301 unique scan aliases across the 206 pairs resolve uniquely in the
local institutional metadata export. The worker verified readable CT
headers for all 301, with zero header extensions, `ct.json` sidecars or
DICOM files beside those CTs. The restricted candidate crosswalk retains
the export's patient aliases, encrypted accessions and exam-date values.
The export lacks an authenticated canonical identifier and session
timestamp binding. **Authenticated coverage is 0/301 scans.**

The checkpoint audit found 73 weight paths in the inspected Project 9 and
Project 10 result roots and 16 candidate manifests. Priority 1B evidence
binds eight configured roster paths to weights, lists eight configured
rosters missing and leaves the other 57 paths without a configured roster.
Canonical membership remains unknown for all 73 paths. The historical
Stage 2 best weights
(`1cf4af5bf792c3114b6fa0a5b4392e2219bd2ae75d33a614b2c8b3ba43b7e20a`)
contain no roster or recorded parent hash. The v2 best weights
(`7e2851e27aaad377c0b546acaa68d3ff5eaed3c55c2db825862dac57340653f2`)
record the autoencoder parent
`07cf1f5d7f38ff1b62366890858d91c43538720d321336739d4d64a4c9e66542`
and no roster. Saved logs report 119 training and 19 validation pairs for
the later Stage 2 runs. The seven-of-seven alias-level test/train collision
from the Priority 1B historical rule replay remains a development constraint.
No authenticated absence of exposure can be inferred.

### JHU reference

Ten JHU records are **DEFERRED** because CTs are missing. The recovered
direct reference candidate is **DEFERRED** pending acquisition identity and anatomical
review. Counts are zero included, eleven deferred and zero excluded.
Three approved roots were readable. The fourth returned `ENOENT` and
was not a mountpoint on the CPU worker. Its nearest existing ancestor is
on NFS. The probe did not return a permission-denied error.

The recovered CT and corrected mask are 512 × 512 × 671 on matched
0.90625 × 0.90625 × 1.0 mm spacing. CT orientation is LAS and the annotation
is LAI. Reversing the annotation slice axis maps every voxel center to the
CT lattice to within 1e-5 voxels. All 2,700,530 nonzero annotation spatial
voxels fall within that CT lattice. Acquisition and landmark correspondence
remain unverified. The prior direct/propagated distinction remains in the
restricted disposition file.

### Input fingerprints

| Input | SHA-256 |
|---|---|
| 206-row `registration_log.csv.bak` | `f2fc84e8e4d690f276707e0a182923914c549111d537c2b207d267012e98a770` |
| 202-row `registration_log.csv.audit_bak` | `d2a643247aa13b436e1bbdb131d99a8e5a9a292d4f2776658aa372de77f1040f` |
| 138-row `registration_log.csv` | `31abcf24fef56ce7d17cdfbf235b07906931d3c08f7a922440be3ff270c838e6` |
| Verified discovery CSV | `8138a0752c907fc7dcae3c80b03d2b315fda99e48e276f9801a623bf4ea5f420` |
| Smoke audit configuration | `7b9e587184facfe4319f69308ca4c916d4adba34c84f74f0851d695c3d1c65ae` |
| Archived Phase 3 ensemble CSV | `6a2f3341ba43692028cc631295cf0728ba6db9a0a1a3ac3495f9069643556465` |
| Job 3427731 stdout | `c612686f16ed7b2b351396cf2f2218014dd6df2a3bece601ac9a6bfbfed612a2` |
| Job 3427731 stderr and preserved Python payload | `f404c673d71c8577808f055dc60b0bda912a2268c356dafbefaec3c2819b8832` |

Hashes for restricted metadata, reference inputs, per-scan masks and
diagnostic shards are in the corresponding protected JSON files.

### Smoke crop replay and provisional registration protocol

Job `3683295` found at least one correctly mapped GI class after alignment to
the NCCT grid in all ten exclusions. The loader's 1.5 mm resampling and
centered 128³ crop returned zero GI voxels in all ten, with 100% target
support in all ten. These current-input results locate the immediate failure
in spatial patch selection. Smoke-time hashes for the excluded masks were
not retained.

The technical registration screen uses the NCCT as the fixed reference.
It records pre-warp moving field of view overlap as a fraction of fixed-grid
volume and post-warp overlap from the binary observed support mask. The
residual loader checks at least 10% post-warp overlap and 100% observed
support in the centered 128³ patch after 1.5 mm resampling. The screen requires
matched registered/support/DVF grids and a finite positive determinant in
every DVF voxel. It records minimum and maximum determinants after expressing
the LPS displacement vectors along the image axes. There is no approved
upper determinant bound. It also records foreground per-organ Dice and
six-connected component counts over common observed support when both
masks are available under the configured `total` dictionary. No threshold
for anatomical overlap, topology or landmarks has qualified reviewer
approval. A technical PASS leaves anatomical acceptance unreviewed.

All 32 retry tasks and the aggregation exited `0:0`. The aggregate
contains one result for each of the 204 candidates.

| Population | Technical PASS | Technical FAIL | Unassessable | Organ overlap/topology recorded | Anatomy unreviewed |
|---|---:|---:|---:|---:|---:|
| Current registration file | 138 | 0 | 0 | 137 | 138 |
| Omitted provisional registrations | 10 | 56 | 0 | 64 | 66 |
| **Total** | **148** | **56** | **0** | **201** | **204** |

Among the omitted rows, 27 failed the registered overlap minimum, 49
failed full patch support and one had a nonpositive determinant. These
failure counts overlap. The determinant extrema were 0.156785 to 1.255489
for the current file and −0.019901 to 1.652661 for omitted provisional
rows. Per-pair physical overlap, patch support, determinant and organ
metrics are in the protected geometry shards. The three rows without
both-mask metrics have no anatomical result. The ten omitted technical
passes still require the same identity, conditioning and independent
review gates as the current records.

Job `3683374` rehashed eight native checkpoint and manifest bindings. None
lists an exact scan alias from the 301 in its recorded training or validation
scans. The current 138-row alias rule replay reproduced 119 training and 19
validation pairs. It also reproduced the seven-of-seven residual test alias
collision. The exact-scan checks do not cover aliases, alternate acquisitions
or parent and teacher exposure.

### Slurm evidence runs

| Job | Scope |
|---|---|
| 3682763 | Registration diff, metadata and reference inventory |
| 3682764 | Phase 3 label and per-file hash inventory across 16 CPU shards |
| 3682815 | Historical producer and checkpoint trace |
| 3683235 | Exact registration filter replay, raw mask dictionaries and JHU lattice check |
| 3683274 | Phase 3 denominator and label aggregation |
| 3683295 | Smoke resampling and crop replay |
| 3683306 | Earlier registration omissions and reference mount probe |
| 3683374 | Weight-bound roster rehash and candidate scan-alias overlap |
| 3683378 | Phase 3 six-case vote replay with normalized singleton axes |
| 3682783 | Initial 12 GB geometry array exhausted memory. Partial results remain preserved. |
| 3683250 | Geometry retry with 48 GB per task in 32 CPU shards |
| 3683275 | Geometry aggregation and pair-coverage verification |
| 3683676 | Protected SHA-256 evidence index |

The protected `SHA256SUMS` indexes the diagnostic scripts and JSON outputs.
The geometry aggregate digest is
`c1423e9da99b2ffd0f328e68fcb840e272ef3ffb8d61755db7b7423c7bcdbb92`.
The Phase 3 aggregate digest is
`f483f4702421e6ee1c4956fba143db2a2e3f9e09db76bedce81c8e3c0c255bae`.
The smoke crop aggregate digest is
`65e626cc22c9bd024b34c258cc3e55079e7f35cd9e70f0762eebd46d9ff94044`.

### Priority 1D entry gates and next prompt

| Branch | Entry decision | Outstanding evidence |
|---|---|---|
| Residual synthesis | BLOCKED | Authenticated patient/session crosswalk, patient-disjoint usable splits, historical mask producer and image binding, qualified anatomical acceptance and review, and portal-venous coverage after exclusions |
| Diffusion comparison | BLOCKED | Residual gates plus checkpoint-bound training and ancestry rosters that resolve Stage 1 and Stage 2 exposure. The historical alias replay provides evidence against independence under the recorded split rule. |
| Segmentation ranking | BLOCKED | Acquisition and anatomical review of the recovered JHU reference, adequate independent direct reference coverage, and parent and teacher checkpoint exposure |
| Lesion eligibility | BLOCKED | Verified training-only host sources and independently reviewed pilot evidence. Utility also requires an independent real holdout. |

**Exact next Codex prompt for Priority 1D**

```text
Read AGENTS.md, docs/hpc_handoff/README.md, docs/hpc_handoff/01_data.md, and the latest appended Priority 1C receipt at docs/hpc_handoff/priority1c_receipt_20261215.md. Recheck the live Slurm queue and verify the authenticated patient/session crosswalk, checkpoint and parent/teacher rosters, historical mask producer bindings, prospective reviewer criteria and anatomical decisions, and reference dispositions against the restricted CHPC evidence. Execute Priority 1D only for branches with satisfied prerequisites. Reconcile one final disposition per input, verify all referenced hashes afresh through Slurm, and publish restricted branch manifests with immutable splits and aggregate READY, DEVELOPMENT_ONLY, or BLOCKED receipts. Report current counts against 138 to 128 pairs and historical splits of 92/19/17 pairs from 47/10/7 patients. Require portal validation and evaluation coverage for residual synthesis and omit a diffusion comparison wherever checkpoint independence is unverified. Retain direct and propagated references separately and invalidate descendants if upstream hashes change. If any gate remains unresolved, record the affected branch as BLOCKED and leave its cohort unfrozen. Stop at the 1D evidence receipt. Use approved CHPC storage and Slurm CPU verification only. Do not use SSH, submit training or synthesis, or disclose raw identifiers.
```

## Targeted 1C closure and 1D entry recheck

The protected output directory for this pass is
`results/provenance_ledger/priority1c_closure_20261215/`. The corpus,
reference, and registration producers were read-only. The foreground crop
was added as an opt-in dataset mode in `a023d7f`, with an exhaustive fallback in `fa6ac74`. Center remains the default
for existing callers. The new mode operates on the common resampled grid,
scores candidate 128³ windows first by retained GI classes and then by
foreground volume, and requires full observed target support. The mode first scores a deterministic set of windows. If none retains foreground with full
support, it checks every valid window center and selects the supported
foreground window nearest the original center. Its shared spatial crop
moves all input channels together. Slurm jobs 3683928 and 3684264 passed the supporting
regression test.

The identity diagnostic inspects the original NIfTI header fields
`descrip`, `aux_file`, `db_name`, `intent_name`, `pixdim` and affine, joins
the discovery records to both local CancerVerse metadata exports, and
inventories colocated sidecars. Candidate study cluster edges include equal
exported patient aliases, identical CT SHA-256 hashes, and high-similarity
fingerprints. The fingerprint rule compares same-shape canonical grids with
spacing within 0.02 mm and affine elements within 1 mm. It compares 1,728
interior samples clipped to −1000 to 1000 HU, requiring standard deviations
above 40 HU, mean absolute difference at most 20 HU and correlation at least
0.995. Scanner agreement is recorded. Connected components are transitive.
These thresholds describe a duplicate screen. It can miss repeat scans
after acquisition geometry, contrast or anatomy changes and cannot
authenticate institutional identity.

Engineering anatomical screen criteria were set before inspecting this
pass's outcomes. Require the prior technical PASS, a finite Jacobian range
within [0.10, 2.00], and at least two of four GI classes with nonzero
foreground in both phases, registered Dice ≥0.30 and a six-connected
component-count ratio ≤5:1. These rules flag cases for development and
review. Qualified clinical thresholds and landmark sign-off are pending.
Protected registration montage rows show fixed CT, registered CT and their
blend, with the mapped source GI overlay where available. The JHU montage
shows the corrected segments superimposed on the recovered direct CT.

The exact acquisition and landmark correspondence for the recovered
reference remains pending. Its slice reversal is the index transform
`(i,j,k) -> (i,j,670-k)`, with identical in-plane spacing and slice step
after reversal. The overlay does not arbitrate clinical contours. The
fourth configured root remains absent on the worker. Local path evidence
cannot establish whether storage was retired or may be mounted later.

| Closure check | Result |
|---|---|
| Identity | 301/301 aliases matched the second export, with 301 consistent patient aliases. The inspected distribution contains date and accession fields. The header and colocated file inventory did not supply authenticated IDs or a session timestamp. |
| Duplicate and study clustering | 45,150 comparisons, 89 geometry matches, 24 also sharing scanner metadata, and 19 identical CT hash edges. No fingerprint or exact CT edge linked different exported aliases. There are 80 clusters, 59 spanning multiple reported exam dates, and zero conflicting cluster splits. |
| Anatomical screen | 87/204 passed all three criteria. Counts by criterion were 148 technical, 202 determinant-range and 122 bilateral two-organ agreement. |
| Foreground crop | 8/10 smoke exclusions recovered nonempty conditioning with full observed target support. Job 3684443 confirmed neither remaining case has a foreground 128³ window with full observed target support. |
| Registration previews | 204 orthogonal blends, of which 192 have a mapped GI overlay. |
| Direct reference | One `SINGLE_CASE_VERIFICATION_PENDING_REVIEW`, ten `BLOCKED_MISSING_CT`. All six declared segments are nonempty, with zero unknown nonzero labels. There was no close sibling match for the missing root. |

The 80 cluster sizes, expressed as scan count → number of clusters, are
2→34, 3→14, 4→9, 5→6, 6→8, 7→4, 8→2, 9→1, 11→1 and 13→1. The protected
clustering artifact retains the exact pairwise edges, connected components
and original split assignments.

### Current Priority 1D disposition

| Branch | Disposition |
|---|---|
| Priority 2 residual synthesis | **DEVELOPMENT_ONLY**. The protected immutable development manifest contains 87 pairs from 48 candidate identity clusters. It passed the cluster, source CT hash, target CT hash and registered CT hash cross-split checks and contains portal-venous pairs in every split. Authenticated external identity and qualified anatomical review remain pending. |
| Historical Stage 2 diffusion comparison | **OMITTED / QUARANTINED**. All seven historical residual test aliases replay to Stage 2 training, and no checkpoint-bound roster establishes an independent comparison. |
| Historical Phase 3 ensemble masks | **QUARANTINED**. Historical producer weights and probability geometry remain unverified. |
| JHU external benchmark | **SINGLE_CASE_VERIFICATION_PENDING_REVIEW** for the recovered direct reference and **BLOCKED_MISSING_CT** for the ten remaining records. |
| Lesion eligibility | **BLOCKED** pending verified training-only hosts and independent pilot review. |

| Development split | Pairs | Candidate identity clusters | Portal-venous pairs |
|---|---:|---:|---:|
| Train | 61 | 37 | 52 |
| Validation | 16 | 8 | 13 |
| Test | 10 | 3 | 9 |

These counts follow the existing hash split and the newly screened
eligibility. The historical 92/19/17 pair and 47/10/7 patient counts refer
to the earlier smoke cohort. The protected disposition ledger accounts for
268 discovery inputs. It records 87 development pairs, 117 screen
exclusions, two registration failures and 62 pairs without a registration
record. The immutable development manifest uses `crop_mode=foreground`
and has SHA-256
`55b3a6f3eda23478e6015bb5eb0bc3dce3d7ef54ea028cae4adeca3029c501bb`.

Slurm jobs 3683929, 3683930 and 3684179 produced the identity and
registration results. The higher-memory retry recovered rows from the
initial shards that exceeded their memory allocations. Jobs 3683931 and
3684197 verified the direct reference, and job 3684151 produced the blends.
Job 3684256 replayed unsuccessful crop attempts with the exhaustive
fallback. Job 3684257 built the final aggregate and protected SHA-256
index, and job 3684258 verified the index. This receipt is the stopping
point at Priority 1D.
