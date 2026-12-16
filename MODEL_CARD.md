# Model card: ventricular_short_axis_3label (v0.3.5)

## Model details

- **Model name:** Ventricular Short Axis 3-Label Segmentation (`ventricular_short_axis_3label`)
- **Version:** `0.3.5`
- **Upstream author and copyright:** Eric Kerfoot, King's College London (`Copyright (c) 2022 Eric Kerfoot`)
- **Source:** MONAI Model Zoo (`https://github.com/Project-MONAI/model-zoo`, hosted at `https://huggingface.co/MONAI/ventricular_short_axis_3label/tree/0.3.5`)
- **License:** MIT License
- **Architecture:** 2D Residual U-Net (`monai.networks.nets.UNet`, `spatial_dims=2`, `in_channels=1`, `out_channels=4`, `channels=[16, 32, 64, 128, 256]`, `strides=[2, 2, 2, 2]`, `num_res_units=2`)
- **Pinned checkpoint checksums:**
  - `models/model.pt`: SHA-256 `464CA796028831F6C9E2B1CDAEBE9AF002FC1D7F494F7A89A63F2079E38837A1`
  - `models/model.ts`: SHA-256 `27D5532401FA6C1883872FA21635ADBB7615981E7F385D0C58DD75B355E340B3`
- **Primary citation:** Kerfoot E., Clough J., Oksuz I., Lee J., King A.P., Schnabel J.A. (2019). Left-Ventricle Quantification Using Residual U-Net. *STACOM 2018*, LNCS vol. 11395, Springer. `https://doi.org/10.1007/978-3-030-12029-0_40`

## Training data provenance and preprocessing

- **Training corpus:** `9,095` unreleased 2D short-axis cine MR slices from King's College London, predominantly end-diastolic frames, stored as `(9095, 256, 256)`.
- **Intensity scaling:** `ScaleIntensityd` (per-image min-max normalization to `[0, 1]`).
- **Training augmentations (`configs/train.json`):** `RandAxisFlipd` (`p=0.5`), `RandRotate90d` (`p=0.5`), `RandSmoothDeformd`, `RandAffined`, `RandSmoothFieldAdjustContrastd`, `RandSmoothFieldAdjustIntensityd`, and `RandGaussianNoised`.
- **Outputs (`configs/metadata.json`):** 4-channel softmax logits/probabilities over `0`: background, `1`: LV blood pool (`lv_pool`), `2`: LV myocardium (`myocardium`), `3`: RV blood pool (`rv_pool`).

## Intended use and known limitations

- **Intended use:** Research-only 2D short-axis cardiac MRI segmentation. Not a medical device.
- **Known limitations observed in CardioQuant:**
  1. End-diastole training bias causes end-systolic segmentation degradation, notably on the RV cavity.
  2. Training slices were standardized to `(256, 256)`; volumes with high in-plane resolution (`<1.0` mm/px) and matrix sizes above `256` degrade under default `256x256` sliding-window inference.
  3. Bundle label convention (`1=LV, 3=RV`) is inverted relative to ACDC (`1=RV, 3=LV`).
  4. 2D slice-by-slice inference has no built-in cross-slice continuity or ED-ES myocardial mass conservation enforcement.
