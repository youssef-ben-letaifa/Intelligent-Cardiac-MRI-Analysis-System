# CardioQuant: Measurement-Aware Quality Control and Cross-Centre Audit of Pretrained Short-Axis Cardiac MRI Segmentation

> **Candidate titles.**
> 1. *CardioQuant: Measurement-Aware Quality Control and Cross-Centre Audit of Pretrained Cardiac MRI Segmentation*
> 2. *When End-Diastole Models Meet End-Systole: Auditing Domain Shift and Automated Quality Control in Short-Axis Cardiac MRI*

## Abstract (draft populated with measured outputs)

Pretrained medical image segmentation bundles are widely distributed without runtime verification of anatomical validity, cross-phase physical conservation, or downstream clinical measurement reliability. We present CardioQuant, an open-source cardiac MRI quantification and Measurement-Aware Quality Control (MA-QC) framework built around the MONAI `ventricular_short_axis_3label` v0.3.5 Residual U-Net, which was trained on unreleased end-diastole-heavy clinical slices from King's College London. Evaluating zero-shot on the uncontaminated ACDC cohort (`100` dev patients, `50` held-out test patients across five pathology groups), we document three critical deployment failure modes: an inverted LV/RV label convention (`1` vs `3`) between the bundle and ACDC, pronounced end-systolic segmentation collapse (held-out `test` RV Dice drops from `0.922` at ED to `0.821` at ES, and LV Dice drops from `0.959` to `0.865`), and spatial-FOV failure on high-resolution scans (`patient057` at `0.703` mm/px improves from `0.573` to `0.884` Dice with reversible 2D FOV normalization). Over-segmentation of the contracted end-systolic LV cavity (`+9.60` mL ESV bias) drives a systematic `-6.15%` bias in LV ejection fraction (`MAE = 6.69%`). To flag unreliable studies without ground truth, MA-QC combines 3D/2D topological invariants, ED-ES myocardial mass conservation, and 4-view dihedral test-time augmentation (TTA) uncertainty. On the locked 50-patient ACDC test split, dev-calibrated MA-QC reaches `AUROC = 0.798` (`AUPRC = 0.914`) compared with `0.778` (`AUPRC = 0.904`) for softmax confidence, while zero-shot physics/TTA rules achieve stronger rank correlation with worst-structure segmentation failure (`Spearman rho = 0.527` vs `0.272`). Filtering to MA-QC `PASS` studies (`n = 9/50`) reduces LV EF MAE to `3.21%` and narrows Bland-Altman limits of agreement from `[-17.2, +4.9]%` to `[-11.3, +5.4]%`.

## 1. Introduction and research gap

Automated short-axis cine cardiac magnetic resonance (CMR) segmentation enables rapid quantification of left and right ventricular end-diastolic volume (EDV), end-systolic volume (ESV), ejection fraction (EF), and myocardial mass (LVM) [1, 2]. While public model zoos distribute ready-to-run checkpoints such as MONAI `ventricular_short_axis_3label` [3, 4], downstream clinical measurement pipelines often treat predicted voxel masks as ground truth. Prior CMR quality-control studies demonstrated the importance of failure detection in large population cohorts via reverse classification accuracy [5], image-quality classification [6], and multi-stage pipelines [7], yet zero-shot MONAI bundle deployments still lack integrated label reconciliation, physical spacing checks, and measurement-aware reliability gating.

CardioQuant makes no claim of a novel segmentation neural architecture. Instead, it contributes a reproducible software and audit framework that (1) resolves boundary geometry and label-convention hazards, (2) quantifies zero-shot phase and resolution domain shift on an uncontaminated external cohort, and (3) evaluates Measurement-Aware Quality Control (MA-QC) against naive softmax confidence.

## 2. Related work

See [RESEARCH_BRIEF.md](RESEARCH_BRIEF.md) for the full related-work matrix comparing Kerfoot et al. [3], Bernard et al. [1], Campello et al. [2], Robinson et al. [5], Tarroni et al. [6], Ruijsink et al. [7], Isensee et al. [8], and Cardoso et al. [4].

## 3. Data, provenance, and leakage-free split protocol

- **Pretrained model.** MONAI `ventricular_short_axis_3label` v0.3.5 (MIT License), a 2D Residual U-Net trained on `9,095` unreleased `(256, 256)` clinical short-axis slices from King's College London, predominantly end-diastolic, using `ScaleIntensityd` and dihedral (`RandAxisFlipd`, `RandRotate90d`) plus smooth intensity/geometric augmentations.
- **Evaluation dataset.** ACDC (`150` patients, `300` ED/ES volumes, University Hospital of Dijon, CC BY-NC-SA 4.0) [1]. Because the KCL training corpus is distinct from Dijon, ACDC provides an uncontaminated external cross-centre evaluation.
- **Patient-level splits.** `dev` (`ACDC database/training/`, `100` patients, `20` per group `DCM/HCM/MINF/NOR/RV`) is used solely for 5-fold patient-level cross-validation and fitting `CalibratedMAQCModel` (`configs/ma_qc_weights.json`). `test` (`ACDC database/testing/`, `50` patients, `10` per group) is locked and untouched until final evaluation.

## 4. Methods

### 4.1 Geometry, label mapping, and reversible 2D FOV normalization

ACDC masks encode `1=RV, 2=MYO, 3=LV`, whereas the MONAI bundle defines `1=LV, 2=MYO, 3=RV`. `cardioquant.io` reconciles ACDC masks to canonical IDs at load time and preserves native NIfTI `affine`, `('L', 'P', 'S')` orientation, and anisotropic voxel spacings (`0.703-1.953` mm in-plane, `5.0-10.0` mm slice thickness). For the spatial ablation (`H3`), `fov_normalize_volume` resamples 2D slices in-plane to `1.5` mm/px and center pads/crops to `256x256` without altering `dz`, then restores softmax probabilities to native resolution prior to `argmax`.

### 4.2 Inference and physical quantification

Baseline inference replicates MONAI `configs/inference.json` (`ScaleIntensityd` + `SliceInferer(roi_size=(256, 256))`). Our `tta4` mode averages softmax probabilities across four dihedral views (`identity`, `flip_h`, `flip_v`, `rot90`) matching the bundle's training symmetries, yielding voxelwise normalized Shannon entropy and per-structure TTA Dice disagreement. Volumes integrate `voxel_count * dx * dy * dz / 1000.0` (mL), `EF = (EDV - ESV) / EDV * 100`, and myocardial mass `LVM = myo_vol * 1.05` g/mL.

### 4.3 Measurement-Aware Quality Control (MA-QC)

Without ground truth, MA-QC extracts 3D connected-component fragmentation, interior slice dropout gaps, interior slice area jumps, mid-ventricular LV-to-myocardium rim containment, ED-to-ES relative myocardial mass discrepancy (`|LVM_ED - LVM_ES| / mean(LVM)`), physiological EF bounds, foreground-rim entropy, margin uncertainty, and 4-view TTA disagreement. We evaluate both an unsupervised physics/TTA rule score (`rule_ma_qc`) and a dev-calibrated standardized logistic classifier (`calibrated_ma_qc`) targeting reliability failure (`|LV EF error| > 5%` or `min structure Dice < 0.80`).

## 5. Experimental results (sourced from `paper/generated/`)

### 5.1 Held-out segmentation accuracy (`tta4`, n = 50 test patients)

Source: [segmentation_test_summary.csv](generated/segmentation_test_summary.csv) and [fig1_subgroup_dice.png](generated/fig1_subgroup_dice.png).

| Phase | Structure | Dice (95% CI) | HD95 mm (95% CI) | Surface Dice @2mm | Empty Rate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| ED | LV Pool | `0.959 (0.951-0.965)` | `3.05 (2.12-4.17)` | `0.945` | `0.0` |
| ED | Myocardium | `0.878 (0.870-0.886)` | `2.88 (2.09-3.91)` | `0.959` | `0.0` |
| ED | RV Pool | `0.922 (0.910-0.933)` | `6.00 (4.80-7.22)` | `0.877` | `0.0` |
| ES | LV Pool | `0.865 (0.835-0.892)` | `8.24 (6.55-10.03)` | `0.787` | `0.0` |
| ES | Myocardium | `0.885 (0.877-0.892)` | `5.21 (4.07-6.55)` | `0.912` | `0.0` |
| ES | RV Pool | `0.821 (0.797-0.844)` | `13.47 (11.42-15.57)` | `0.759` | `0.0` |

![Subgroup Dice distributions on held-out ACDC test](generated/fig1_subgroup_dice.png)

### 5.2 Clinical measurement agreement (`n = 50` test patients)

Sources: [clinical_test_baseline.csv](generated/clinical_test_baseline.csv), [clinical_test_tta4.csv](generated/clinical_test_tta4.csv), [clinical_test_maqc_pass.csv](generated/clinical_test_maqc_pass.csv), [fig2_bland_altman.png](generated/fig2_bland_altman.png).

| Variant | Cohort | LV EF MAE (%) | LV EF Bias (%) | LV EF 95% LoA (%) | LV Mass MAE (g) | RV EF MAE (%) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Baseline (1-view) | All test (`n=50`) | `7.08 (5.64-8.64)` | `-6.60` | `[-18.7, +5.5]` | `8.36` | `10.18` |
| Dihedral TTA4 | All test (`n=50`) | `6.69 (5.42-8.07)` | `-6.15` | `[-17.2, +4.9]` | `7.73` | `8.66` |
| TTA4 + MA-QC `PASS` | Accepted (`n=9`) | `3.21 (0.75-5.92)` | `-2.91` | `[-11.3, +5.4]` | `6.46` | `7.23` |

![Bland-Altman LV EF agreement by MA-QC status](generated/fig2_bland_altman.png)

### 5.3 Quality control comparison and ablations

Sources: [qc_comparison.csv](generated/qc_comparison.csv), [risk_coverage.csv](generated/risk_coverage.csv), [summary_metrics.json](generated/summary_metrics.json), [fig3_risk_coverage.png](generated/fig3_risk_coverage.png).

| Method | Test AUROC | Test AUPRC | Spearman vs `|EF err|` | Spearman vs `1 - minDice` |
| :--- | :--- | :--- | :--- | :--- |
| `calibrated_ma_qc` | `0.798` | `0.914` | `0.476` | `0.404` |
| `rule_ma_qc` (zero-shot) | `0.780` | `0.869` | `0.380` | `0.527` |
| `anatomy_mass_only` | `0.730` | `0.884` | `0.402` | `0.393` |
| `uncertainty_only` | `0.758` | `0.901` | `0.403` | `0.339` |
| `confidence_baseline` | `0.778` | `0.904` | `0.566` | `0.272` |

On the 5-fold `dev` CV (`n=100`, `fail_rate=0.60`), `calibrated_ma_qc` scored `AUROC = 0.730` (`AUPRC = 0.837`) vs `0.761` for `confidence_baseline`. On held-out `test`, `calibrated_ma_qc` achieved the highest AUROC (`0.798`) and AUPRC (`0.914`), while `rule_ma_qc` showed the strongest rank correlation with worst-structure segmentation collapse (`0.527` vs `0.272`). Meanwhile, softmax confidence tracked uniform ES LV EF bias slightly better along the `60-80%` selective coverage curve (`5.50%` vs `5.72%` MAE at `60%` coverage).

In the spatial FOV ablation across all `6` oversized ACDC patients (`>256` px; [ablation_oversized_per_patient.csv](generated/ablation_oversized_per_patient.csv)), reversible 2D FOV normalization raised mean Dice from `0.853` to `0.904` (`0.841 -> 0.903` on the `5` `dev` oversized studies), rescuing `patient057` (`428x512`, `0.703` mm/px) from `0.573` to `0.884` Dice (`+0.312`), whereas applying global resampling across the `50` `test` scans (`49` with `<=256` px and `patient147` at `232x288`, `1.736` mm/px) slightly reduced mean Dice (`0.880 -> 0.878`).

![Selective risk-coverage curves](generated/fig3_risk_coverage.png)

### 5.4 Failure analysis

Sources: [failure_cases_worst4.csv](generated/failure_cases_worst4.csv) (and `paper/generated/fig4_failure_gallery.png`, generated locally when ACDC is present and excluded from Git to avoid redistributing ACDC MRI slices). The four lowest-Dice test cases (`patient108` HCM `0.56`, `patient114` HCM `0.60`, `patient103` MINF `0.61`, `patient105` HCM `0.63`) all occur at end-systole, driven by RV cavity truncation or LV blood-pool over-segmentation inside hypertrophied myocardium. MA-QC flagged three of four as `REJECT` and one (`patient108`) as `REVIEW`.

## 6. Limitations, bias, and intended use

- **Single external centre.** ACDC spans one clinical centre and one scanner vendor family (Siemens). Multi-vendor M&Ms generalization remains untested locally pending UB data-access approval.
- **High failure prevalence under strict criteria.** With `|EF_err| > 5%` or `min_dice < 0.80`, `72%` of held-out ACDC patients fail at least one criterion (mostly ES RV degradation), leaving only `9/50` studies in `PASS`. Thresholds should be tuned per target clinical tolerance (`LV`-only vs biventricular).
- **Non-diagnostic status.** CardioQuant is intended strictly for research benchmarking, dataset auditing, and pipeline reliability engineering.

## 7. References

1. Bernard O. et al. "Deep Learning Techniques for Automatic MRI Cardiac Multi-structures Segmentation and Diagnosis: Is the Problem Solved?" *IEEE Trans. Med. Imaging*, 37(11):2514-2525, 2018. DOI: `10.1109/TMI.2018.2837502`.
2. Campello V. M. et al. "Multi-Centre, Multi-Vendor and Multi-Disease Cardiac Segmentation: The M&Ms Challenge." *IEEE Trans. Med. Imaging*, 40(12):3543-3554, 2021. DOI: `10.1109/TMI.2021.3090082`.
3. Kerfoot E. et al. "Left-Ventricle Quantification Using Residual U-Net." *STACOM 2018*, LNCS vol. 11395, Springer, 2019. DOI: `10.1007/978-3-030-12029-0_40`.
4. Cardoso M. J. et al. "MONAI: An open-source framework for deep learning in healthcare." *arXiv:2211.02701*, 2022. DOI: `10.48550/arXiv.2211.02701`.
5. Robinson R. et al. "Automated quality control in image segmentation: application to the UK Biobank cardiovascular magnetic resonance imaging study." *J. Cardiovasc. Magn. Reson.*, 2019. DOI: `10.1186/s12968-019-0523-x`.
6. Tarroni G. et al. "Learning-Based Quality Control for Cardiac MR Images." *IEEE Trans. Med. Imaging*, 2019. DOI: `10.1109/TMI.2018.2877645`.
7. Ruijsink B. et al. "Fully Automated, Quality-Controlled Cardiac Analysis From CMR: Validation and Large-Scale Application to Characterize Cardiac Function." *JACC: Cardiovasc. Imaging*, 2020. DOI: `10.1016/j.jcmg.2019.05.030`.
8. Isensee F. et al. "nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation." *Nature Methods*, 2021. DOI: `10.1038/s41592-020-01008-z`.
9. Bland J. M., Altman D. G. "Statistical methods for assessing agreement between two methods of clinical measurement." *The Lancet*, 327(8476):307-310, 1986. DOI: `10.1016/S0140-6736(86)90837-8`.
