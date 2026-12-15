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
