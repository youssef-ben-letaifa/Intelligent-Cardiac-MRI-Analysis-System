# Research brief: CardioQuant

## 1. Target user and problem

CardioQuant targets biomedical imaging researchers and cardiac MRI pipeline engineers evaluating automated ventricular segmentation models outside their training domain.

Pretrained cardiac MRI bundles produce pixel masks without checking physical geometry, cross-phase consistency, or downstream measurement validity. When deployed out-of-distribution on multi-pathology short-axis cine stacks, silent segmentation failures corrupt derived left ventricular end-diastolic volume (EDV), end-systolic volume (ESV), ejection fraction (EF), and myocardial mass (LVM). In Phase 1 discovery on the MONAI `ventricular_short_axis_3label` v0.3.5 bundle (trained on unreleased King's College London end-diastole-heavy data), preliminary probes on ACDC already revealed three silent failure modes: inverted LV/RV label IDs (`1` and `3`), sharp end-systolic right ventricular Dice drops (`0.866` ED to `0.472` ES on `patient050`), and resolution mismatch collapse on high-resolution FOVs (`patient057` at `0.703` mm spacing: LV `0.776`, MYO `0.586`, RV `0.522`).

## 2. Primary research question

Can a training-free, measurement-aware quality control (MA-QC) framework that combines 3D/2D anatomical plausibility invariants, cross-phase ED-to-ES myocardial mass conservation, and dihedral test-time augmentation (TTA) uncertainty detect failing cardiac MRI segmentations and high-error EF/volume estimates on an external multi-pathology cohort more accurately than mean softmax confidence alone?

## 3. Falsifiable hypotheses

1. Domain-shift and phase-asymmetry baseline (H1). On the uncontaminated ACDC cohort (`100` dev patients, `50` held-out test patients), the KCL-trained MONAI bundle exhibits significantly lower Dice and higher HD95 on end-systolic frames and atypical voxel spacings than on standard end-diastolic frames, widening Bland-Altman limits of agreement for EF and ventricular volumes.
2. Measurement-aware quality control (H2). On the held-out 50-patient ACDC test set (with QC parameters calibrated strictly on the 100-patient dev split), MA-QC achieves higher AUROC and average precision than naive mean foreground softmax confidence for flagging cases with clinically meaningful errors (defined a priori as LV EF absolute error > 5 percentage points or minimum structure Dice < 0.80), and rejecting flagged cases reduces EF MAE and tightens Bland-Altman limits of agreement on accepted studies.
3. Spatial normalization sensitivity ablation (H3). Resampling or padding high-resolution atypical FOVs toward the bundle's native pixel spacing (`~1.5` mm) and `(256, 256)` FOV improves segmentation accuracy on oversized scans (`>256` pixels) relative to raw `SliceInferer` `256x256` sliding windowing, which we test as a controlled preprocessing ablation.

## 4. Primary original contribution and differentiation from upstream work

CardioQuant's primary original contribution is **Measurement-Aware Quality Control (MA-QC)** for automated short-axis cardiac MRI quantification, paired with a rigorous cross-centre domain-shift benchmark of the MONAI bundle.

Why CardioQuant is more than a thin MONAI bundle wrapper:
- Upstream `ventricular_short_axis_3label` only runs 2D `SliceInferer` over raw NIfTI slices and saves unvalidated integer masks using bundle label IDs (`1=LV, 2=MYO, 3=RV`).
- CardioQuant adds reversible geometry handling for anisotropic stacks (`5-10` mm slice thickness), explicit dataset-boundary label reconciliation (`ACDC {1:RV, 2:MYO, 3:LV}` to canonical `{1:LV, 2:MYO, 3:RV}`), physical-spacing Simpson's rule EDV/ESV/SV/EF/LVM computation, 4-view dihedral TTA uncertainty (grounded in the bundle's documented `RandAxisFlipd` and `RandRotate90d` training symmetries), cross-phase ED-ES myocardial mass conservation and anatomical topology checks, patient-level dev/test calibration and evaluation, and a reproducible CLI plus interactive review app.

## 5. Intended use and explicit non-goals

Intended use. Non-diagnostic research benchmarking, automated segmentation auditing, and quantitative reproducibility analysis on short-axis cine cardiac MRI.

Explicit non-goals:
- Not a certified medical device or clinical diagnostic tool.
- No training or pretraining of a new segmentation U-Net from scratch.
- No patient-data EHR integration or DICOM PACS deployment.
- No temporal 4D optical-flow tracking claims beyond independent 2D slice-stack ED/ES evaluation.

## 6. Related work

| Method or resource | Scope | Key contribution | Gap addressed by CardioQuant | Source |
| :--- | :--- | :--- | :--- | :--- |
| Kerfoot et al. (2019) / MONAI bundle | 2D Residual U-Net on KCL cine MRI | Pretrained 3-label short-axis bundle (`v0.3.5`) | No label mapping for ACDC, no quantification, no QC or uncertainty | [DOI: 10.1007/978-3-030-12029-0_40](https://doi.org/10.1007/978-3-030-12029-0_40) |
| Bernard et al. (2018) ACDC | 150 patients, 5 pathology groups | Standard short-axis benchmark and evaluation protocol | Benchmark dataset; does not provide automated runtime QC | [DOI: 10.1109/TMI.2018.2837502](https://doi.org/10.1109/TMI.2018.2837502) |
| Campello et al. (2021) M&Ms | Multi-centre, multi-vendor CMR | Demonstrates severe cross-vendor/centre domain drop | Dataset requires UB DTA; motivates external generalization audit | [DOI: 10.1109/TMI.2021.3090082](https://doi.org/10.1109/TMI.2021.3090082) |
| Robinson et al. (2019) | UK Biobank CMR segmentation QC | Reverse-classification accuracy (RCA) for mask QC | Requires reference atlas registration per test scan; slow on CPU | [DOI: 10.1186/s12968-019-0523-x](https://doi.org/10.1186/s12968-019-0523-x) |
| Tarroni et al. (2019) | Learning-based CMR image QC | Supervised quality classification for CMR artifacts | Focuses on input image quality, not downstream EF/mass consistency | [DOI: 10.1109/TMI.2018.2877645](https://doi.org/10.1109/TMI.2018.2877645) |
| Ruijsink et al. (2020) | Automated quality-controlled CMR | Pre- and post-analysis QC for biobank EF analysis | Coupled to proprietary/UKBB workflow; not packaged for MONAI bundles | [DOI: 10.1016/j.jcmg.2019.05.030](https://doi.org/10.1016/j.jcmg.2019.05.030) |
| Isensee et al. (2021) nnU-Net | Self-configuring biomedical U-Net | Top-performing supervised baseline when trained on ACDC | Requires ACDC training; CardioQuant audits zero-shot pretrained bundles | [DOI: 10.1038/s41592-020-01008-z](https://doi.org/10.1038/s41592-020-01008-z) |
| Cardoso et al. (2022) MONAI | Healthcare deep learning framework | Standardized bundle format and transforms | Infrastructure layer; domain-specific cardiac QC and metrics live here | [DOI: 10.48550/arXiv.2211.02701](https://doi.org/10.48550/arXiv.2211.02701) |
