# Provenance and license audit

## 1. Software, model, and dataset inventory

| Asset | Identifier / Source | Version / Commit | License / Terms | Redistribution in Git |
| :--- | :--- | :--- | :--- | :--- |
| CardioQuant codebase (Rust + Python) | Original repository code | `v0.2.0` | MIT License (code only) | Yes |
| MONAI `ventricular_short_axis_3label` | `https://huggingface.co/MONAI/ventricular_short_axis_3label/tree/0.3.5` | `v0.3.5` | MIT License (`Copyright (c) 2022 Eric Kerfoot`) | Excluded (`artifacts/` in `.gitignore`); acquired via `scripts/download_model.py` |
| ACDC Dataset | `https://www.creatis.insa-lyon.fr/Challenge/acdc/` | 150-patient release (`training` 100, `testing` 50) | CC BY-NC-SA 4.0, non-commercial research only, mandatory citation | Excluded (`ACDC database/` in `.gitignore`) |
| M&Ms Dataset (optional adapter) | `https://www.ub.edu/mnms/` | Not staged locally | UB academic research DTA / registration required | Excluded (`data/` in `.gitignore`); not redistributed |
| MONAI framework & `monai[fire]` | `https://github.com/Project-MONAI/MONAI` | `1.6.2` | Apache-2.0 | Dependency only |
| Rust crates (`Cargo.toml`) | crates.io (`axum`, `safetensors`, `matrixmultiply`, `rayon`, `flate2`, `png`, `clap`, `tokio`) | Pinned in `Cargo.lock` | MIT / Apache-2.0 | Dependencies only |
| PyTorch, NiBabel, SimpleITK, SciPy | PyPI packages | Pinned in `pyproject.toml` / `REPRODUCIBILITY.md` | BSD / MIT / Apache-2.0 | Dependencies only |

## 2. Checksums and verification of pretrained weights

Downloaded via `python -m monai.bundle download --name ventricular_short_axis_3label --version 0.3.5 --bundle_dir ./artifacts/pretrained/` and exported to Safetensors for Rust via `scripts/export_weights.py`:

- `models/model.pt`: `6,533,160` bytes, SHA-256 `464ca796028831f6c9e2b1cdaebe9af002fc1d7f494f7a89a63f2079e38837a1`
- `models/model.ts`: `6,631,889` bytes, SHA-256 `27d5532401fa6c1883872fa21635adbb7615981e7f385d0c58dd75b355e340b3`
- `models/model.safetensors` (local export from `model.pt`): `6,504,200` bytes, SHA-256 `98b2a0b1867a19882a8326e48c9480fc06f481b0e847543a23f8ca40c88a8ae4`

## 3. Training provenance and overlap / leakage analysis

1. **Bundle training data vs ACDC.** `artifacts/pretrained/ventricular_short_axis_3label/docs/README.md` states that the checkpoint was trained on `9,095` unreleased 2D `(256, 256)` clinical short-axis MR slices from King's College London (KCL), predominantly end-diastolic frames, and explicitly lists ACDC and Sunnybrook as distinct public alternatives. ACDC was acquired at the University Hospital of Dijon, France. Therefore, there is **no known patient or centre overlap** between the KCL checkpoint training set and ACDC.
2. **Sample artifact inside bundle docs.** `docs/SC-N-2-3-0.npy` in the bundle repository is a Sunnybrook Cardiac Data example slice (`256x256`). CardioQuant does not evaluate on Sunnybrook.
3. **Internal ACDC split discipline.** To prevent data leakage during MA-QC threshold calibration or any preprocessing tuning, `ACDC database/training/` (`patient001`–`patient100`, 100 patients) is designated exclusively as the `dev` split (for 5-fold patient-level cross-validation and calibration), while `ACDC database/testing/` (`patient101`–`patient150`, 50 patients) is held out strictly at the patient level for locked final evaluation. ED and ES volumes from the same patient always remain in the same split.

## 4. Exact input/output contract mismatches discovered

- **Label mapping.** Bundle outputs `0=background, 1=lv_pool, 2=myocardium, 3=rv_pool`. ACDC ground truth uses `0=background, 1=rv_pool, 2=myocardium, 3=lv_pool`. CardioQuant defines a single canonical internal convention matching the bundle (`1=LV, 2=MYO, 3=RV`) and remaps ACDC labels at the `io` reader boundary.
- **Spatial dimensions.** Bundle training padded or cropped 2D slices to `(256, 256)`. Six ACDC patients (`12` volumes) exceed `256` pixels on at least one axis (up to `(428, 512)` on `patient057`). `SliceInferer` in `inference.json` runs `256x256` sliding-window inference directly, which introduces FOV mismatch on high-resolution scans (`0.703` mm/px).
- **License boundary.** CardioQuant source code is MIT-licensed, matching the MONAI bundle's MIT license, while ACDC data usage remains governed by CC BY-NC-SA 4.0 non-commercial research terms. No ACDC files or pretrained weights are committed to Git.
