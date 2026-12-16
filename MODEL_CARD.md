# Model card: ventricular_short_axis_3label (v0.3.5)

## Model details

- **Model name:** Ventricular Short Axis 3-Label Segmentation (`ventricular_short_axis_3label`)
- **Version:** `0.3.5`
- **Upstream author and copyright:** Eric Kerfoot, King's College London (`Copyright (c) 2022 Eric Kerfoot`)
- **Source:** MONAI Model Zoo (`https://github.com/Project-MONAI/model-zoo`, hosted at `https://huggingface.co/MONAI/ventricular_short_axis_3label/tree/0.3.5`)
- **License:** MIT License
- **Architecture:** 2D Residual U-Net (`monai.networks.nets.UNet`, `spatial_dims=2`, `in_channels=1`, `out_channels=4`, `channels=[16, 32, 64, 128, 256]`, `strides=[2, 2, 2, 2]`, `num_res_units=2`)
- **Pinned checkpoint checksums:**
  - `models/model.pt`: SHA-256 `464ca796028831f6c9e2b1cdaebe9af002fc1d7f494f7a89a63f2079e38837a1`
  - `models/model.ts`: SHA-256 `27d5532401fa6c1883872fa21635adbb7615981e7f385d0c58dd75b355e340b3`
  - `models/model.safetensors` (local export for Rust inference via `scripts/export_weights.py`): SHA-256 `98b2a0b1867a19882a8326e48c9480fc06f481b0e847543a23f8ca40c88a8ae4`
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
