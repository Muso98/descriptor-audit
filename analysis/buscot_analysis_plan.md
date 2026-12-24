# BUS-CoT replication: analysis plan
Written 2026-12-23, after inspecting the annotation files (descriptor and pathology tables included) and before training any model on these images. It is not a public preregistration.

**Question.** Does the descriptor audit used on CBIS-DDSM and BrEaST give the same kind of result on a larger ultrasound set?

**Primary set.** B-mode records of BUS-Lesion with all four descriptor fields, without the sources "Web data" and "ROCO". Expected: 3,815 lesions, 1,992 patient IDs, 1,764 malignant.
Of these, 1,849 (TFUSL) come from one public teaching site, ultrasoundcases.info, so this is not a consecutive clinical series.

**Descriptors (11, binary).** Only the four fields that were rated separately:
- edge: edge_not_regular, edge_irregular
- boundary: boundary_not_clear, boundary_somewhat_unclear_or_worse, boundary_unclear
- calcification: calc_definite, calc_micro ("SuspectedCalcification" is counted as absent for both)
- echo: echo_hypoechoic (low or slightly low), echo_anechoic, echo_complex_cystic_solid, echo_heterogeneous

Ordinal fields are coded cumulatively, so terms inside one field are nested and not independent.
The templated text is not used: shape is a one-to-one relabel of edge, margin type a one-to-one relabel of boundary, and orientation equals box height > width in normalised coordinates.

**Models.** Black-box and CBM (ConvNeXt-Tiny, same losses as before), frozen-feature logistic regression. 5-fold CV x 3 seeds, 15 epochs, batch 32. Folds and the inner validation split are grouped by patient, with near-duplicate crops merged into one group. Checkpoint chosen on inner validation only. No prototype model.

**Analysis.**
1. AUROC, 3-seed ensemble of fold-standardised logits, patient-cluster bootstrap. CBM non-inferior if the lower 95% limit of the difference from the black box is above -0.03.
2. AIPW reliance (model output, SD units) and AIPW diagnostic weight (pathology) per descriptor. Covariates: descriptors of the other fields, log relative box area, box aspect ratio, source, measurement marker, manual annotation, image size, fold. Propensity clipped to 0.05-0.95.
3. H2: Spearman correlation of reliance and diagnostic weight over the 11 descriptors, with a patient-cluster bootstrap interval. Supported only if the lower 95% limit is above 0.
4. Size: the same estimates without box area and aspect ratio.
5. CBM intervention effect against the CBM's own AIPW reliance (Spearman).

**Sensitivity.** Without TFUSL; without images carrying measurement markers or manual annotations; one descriptor per field (edge_irregular, boundary_unclear, calc_definite, echo_hypoechoic; estimates only, no correlation).

**Limits known now.** No posterior features, so the BrEaST posterior-shadowing finding cannot be tested. Size is relative to the image, not mm. Blinding of the readers to pathology is not reported. All results are reported whichever way they come out.
