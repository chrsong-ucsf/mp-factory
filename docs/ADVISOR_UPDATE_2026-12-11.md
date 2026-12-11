# MultiPhase-GI research update
Chris Song · December 11, 2026 · Projects 9A and 10

**My recommendation is to prioritize a matched review of GI segmentation on the Johns Hopkins (JHU) cases.** Swin-UNETR had the highest recorded average overlap in the internal comparison. The expert review leaves the most important question open. Does training on filtered model-generated labels improve segmentation on the same patients, especially for the duodenum?

For contrast synthesis, the historical outputs showed substantial error. Before scaling training, I want to establish how much the model improves on simply retaining the input scan or adjusting its intensity.

**Evidence status.** These are exploratory observations from the [historical tables 1–4](SHOWCASE.md) and [December 7 artifact inventory](POST_REMEDIATION_VERIFICATION_SUMMARY.md). The inventory confirms file counts and checkpoint availability at that time. I could not verify a newer cluster release or recompute the figures from raw predictions for this update. Patient overlap with training remains unresolved.

## 1. Project 9A · GI segmentation

I compared MedNeXt and Swin-UNETR with TotalSegmentator for four GI organs. The first training stage uses existing labels. In Phase 2, the pipeline combines model predictions, screens cases for disagreement and disconnected regions, and can ignore disputed voxels during training. The question is whether that extra supervision improves agreement with expert contours.

### Internal comparison

The historical comparison covers 427 scans. Dice measures spatial overlap, with 1 indicating perfect agreement. These values describe agreement with the internal reference labels. The number of independent, previously unseen patients still needs verification.

| Model | Stomach | Duodenum | Small bowel | Colon | Reported mean Dice |
|---|---:|---:|---:|---:|---:|
| TotalSegmentator | 0.820 | 0.669 | 0.718 | 0.719 | 0.725 |
| MedNeXt, Phase 2 | 0.812 | 0.661 | 0.782 | 0.764 | 0.747 |
| Swin-UNETR, Phase 2 | 0.845 | 0.727 | 0.814 | 0.804 | 0.791 |

Swin-UNETR scored 0.066 above TotalSegmentator on the reported mean. The largest differences were in small bowel (+0.096) and colon (+0.085). All three models scored lowest on the duodenum. Because this table compares different architectures and lacks their Phase 1 counterparts, it cannot isolate the effect of Phase 2 training.

### What the expert comparison changes

The JHU table contains 47 model–scan evaluations across **five patients**. Six expert annotation volumes provided references for 11 scans, including labels transferred between contrast phases. Motion between phases can affect these comparisons.

| Model | Earlier evaluation, 11 scans from 5 patients | Phase 2, 1 scan from 1 patient |
|---|---:|---:|
| TotalSegmentator | 0.761 | — |
| MedNeXt | 0.518 | 0.872 |
| Swin-UNETR | 0.485 | 0.913 |
| Ensemble | 0.678 | 0.899 |

The columns cover different samples. **Subtracting them would overstate what we know about training gains.** TotalSegmentator had the highest recorded mean among methods evaluated on all 11 scans. Both earlier learned models recorded zero small-bowel Dice across those scans. I need to inspect predicted voxel counts, label mapping, reference coverage and image alignment before attributing those zeros to model failure.

For visual review, see the [expert contour comparison](figures/showcase/BDMAP_00242114_radiologist_gt_comparison.png) and [adjacent slices](figures/showcase/BDMAP_00242114_montage.png) from the same historical example. I suggest checking where the stomach transitions into the duodenum and whether bowel contours remain continuous across slices. This example illustrates the review process and does not establish cohort performance.

## 2. Project 10 · Contrast synthesis and synthetic lesions

I worked on generating arterial and portal venous CT from noncontrast CT using an autoencoder and a conditional diffusion model. I also developed a separate evaluation for synthetic liver and pancreatic lesions with programmed changes in intensity across phases.

### How closely did synthesis reproduce the target?

Across 138 historical synthesized volumes, the mean absolute intensity error was **233.4 Hounsfield units (HU)** overall and **234.1 HU** within the reported body mask. Structural similarity averaged **0.160**, and intensity correlation averaged **0.249**. Restricting evaluation to the body barely changed the error. Excluding background alone therefore appears unlikely to resolve the discrepancy.

The pooled values leave several explanations open, including registration error, intensity conversion and failure to reproduce enhancement. I would inspect [paired image examples](figures/project10_clinical_turing_comparison.png) alongside the registered input and target, then measure errors separately by phase and tissue. The images are illustrative and provide no reader-study result.

### What did the lesion generator produce?

The historical manifest lists 1,990 saved lesions. The table shows mean intensity in HU across phases.

| Programmed lesion type | Saved lesions | Noncontrast | Arterial | Portal venous |
|---|---:|---:|---:|---:|
| Hepatocellular carcinoma | 500 | 74.9 | 188.1 | 81.9 |
| Pancreatic ductal adenocarcinoma | 499 | 76.9 | 54.3 | 58.1 |
| Hemangioma | 495 | 77.9 | 143.7 | 141.2 |
| Hepatic metastasis | 496 | 75.3 | 86.8 | 83.1 |

The [generated curves](figures/project10_tumor_kinetics_curves.png) show distinct programmed patterns. For example, the first group peaks in the arterial phase while the third remains elevated in the portal phase. These averages cannot establish spatial realism, successful placement inside the intended organ, or benefit for detecting real tumors. Failed attempts missing from the manifest also prevent estimating generation success.

## 3. Proposed next steps and decisions

1. **Reconcile the cohorts first.** Link each checkpoint to its training patients, identify repeated scans and document exclusions. Keep unknown overlap separate. Reconcile the 1,735 initial and 1,632 Phase 2 audit rows with the 427 comparison rows before describing any group as held out.
2. **Run the matched JHU comparison.** Evaluate both training stages and TotalSegmentator on identical scans and reviewed organs. Report directly annotated scans separately from transferred labels. Deliver patient-level Dice, boundary error in millimeters, missing predictions and representative failures. With five patients, show each patient's results and treat the comparison as exploratory.
3. **Test whether synthesis adds value.** Compare a model that predicts the change from noncontrast CT against unchanged input and a phase-specific intensity adjustment learned from training patients. Include historical diffusion only where case identity and training exposure are documented. Select checkpoints on validation patients and compare tissue error, regional enhancement bias and anatomy preservation on separate test patients. Scale training only if the model consistently improves on both simple baselines without degrading anatomy.
4. **Audit lesions before testing augmentation.** Check organ containment and intended enhancement per lesion. If those checks pass, compare training with and without synthetic lesions on the same independent real cases.

**For discussion:** Would it be feasible to obtain additional directly annotated cases, particularly for the duodenum and small bowel? That would help determine whether the internal pattern holds beyond the five JHU patients.

The [evaluation workflow](CHPC_CLOSEOUT.md) at revision `29fa91e` implements the planned comparisons. A completed run requires a verified release and review of exclusions. The [withdrawn results registry](QUARANTINE_REGISTRY.md) documents earlier outputs excluded from interpretation.
