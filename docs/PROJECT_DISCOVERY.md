# Project discovery and environment audit

Date of audit. 2026-12-15.
Workspace. Repository root (`<workspace_root>`).

## 1. Hardware and operating system

- Operating system. Microsoft Windows 11 Home Single Language, version 10.0.26300, 64-bit.
- Processor. AMD Ryzen 9 270 w/ Radeon 780M Graphics (8 physical cores, 16 logical processors).
- System memory. 31.26 GB RAM.
- Disk space. 732.7 GB free on the system drive.
- GPU acceleration. None for CUDA. `nvidia-smi` is absent, and `Win32_VideoController` reports only integrated AMD Radeon 780M Graphics. All PyTorch and MONAI execution runs on CPU.
- Python and tooling. CPython 3.11.9, `uv`, and Git 2.56.1 are installed. A dedicated project virtual environment (`.venv`) was created with `monai==1.6.2`, `torch==2.15.0` (CPU), `nibabel==5.5.0`, `simpleitk==2.5.8`, `scipy==1.17.1`, `numpy==2.4.6`, `pandas==3.1.2`, `scikit-learn==1.9.1`, `matplotlib==3.11.2`, `pydantic==2.14.4`, `typer==0.29.3`, `pytest==9.2.0`, and `ruff==0.17.7`.

## 2. Existing workspace contents

The workspace already contains `ACDC database/` (preserved untouched and excluded from Git via `.gitignore`).

- `ACDC database/training/`: 100 patient directories (`patient001` through `patient100`), 20 per pathology group (`DCM`, `HCM`, `MINF`, `NOR`, `RV`), plus `MANDATORY_CITATION.md`.
- `ACDC database/testing/`: 50 patient directories (`patient101` through `patient150`), 10 per pathology group (`DCM`, `HCM`, `MINF`, `NOR`, `RV`), plus `MANDATORY_CITATION.md`.
- `ACDC database/LICENSE_TERMS.md`: CC BY-NC-SA 4.0 non-commercial research license and mandatory citation to Bernard et al. (2018).
- `ACDC database/script_acdc_visu.ipynb`: reference visualization notebook provided with the dataset.
- `ACDC database/STATE-OF-THE-ART-nnUNet-method.md`: note pointing to `creatis-myriad/ASCENT` nnU-Net baseline.

## 3. ACDC dataset geometry and metadata audit

All 150 patients have `Info.cfg`, `*_4d.nii.gz`, and paired End-Diastolic (ED) and End-Systolic (ES) 3D NIfTI volumes with expert ground-truth masks (`300` `_gt.nii.gz` files total, zero missing pairs).

- Orientation. All 300 ED and ES volumes share `('L', 'P', 'S')` axis codes from `nibabel.aff2axcodes`.
- In-plane matrix sizes. `37` distinct `(H, W)` shapes exist, ranging from `(154, 224)` to `(428, 512)`. Six patients (`12` ED/ES volumes: `patient038`, `patient057`, `patient085`, `patient089`, `patient100`, plus one additional volume among the 12) exceed `256` pixels along at least one axis.
- Voxel spacing. Training in-plane spacing spans `0.703` to `1.920` mm (median `1.562` mm); testing spans `1.367` to `1.953` mm (median `1.484` mm). Slice spacing spans `5.0` to `10.0` mm (median `10.0` mm) in both splits, confirming anisotropic 2D short-axis cine stacks where naive isotropic 3D resampling is inappropriate.
- Frame indices. `ED` is frame `1` or `4` in `training` (`{1, 4}`) and `1` in `testing`. `ES` spans frames `6` to `16` in `training` and `6` to `15` in `testing`. Total cine frames (`NbFrame`) span `12` to `35`.
- Ground-truth labels. Integer values `{0, 1, 2, 3}` corresponding to `0` background, `1` RV cavity, `2` LV myocardium, and `3` LV cavity.

## 4. Upstream MONAI baseline bundle audit

The bundle `ventricular_short_axis_3label` version `0.3.5` was verified in `Project-MONAI/model-zoo` (`model_info.json` source `https://huggingface.co/MONAI/ventricular_short_axis_3label/tree/0.3.5`) and downloaded via `python -m monai.bundle download` into `artifacts/pretrained/ventricular_short_axis_3label`.

- Checksums. `models/model.pt` SHA-256 is `464CA796028831F6C9E2B1CDAEBE9AF002FC1D7F494F7A89A63F2079E38837A1` (`6,533,160` bytes). `models/model.ts` SHA-256 is `27D5532401FA6C1883872FA21635ADBB7615981E7F385D0C58DD75B355E340B3` (`6,631,889` bytes).
- License. MIT License (`Copyright (c) 2022 Eric Kerfoot`).
- Network. 2D Residual U-Net (`monai.networks.nets.UNet`, `channels=[16, 32, 64, 128, 256]`, `strides=[2, 2, 2, 2]`, `num_res_units=2`, `in_channels=1`, `out_channels=4`).
- Label convention conflict. Bundle `configs/metadata.json` defines `1=lv_pool`, `2=myocardium`, `3=rv_pool`. ACDC defines `1=RV`, `2=MYO`, `3=LV`. Labels `1` and `3` are swapped and must be explicitly remapped at the dataset boundary.
- Training provenance. `docs/README.md` states the weights were trained on `9,095` unreleased 2D `(256, 256)` clinical MR slices from King's College London, predominantly at end-diastole, with random axis flips, 90-degree rotations, smooth deformation, affine, contrast/intensity fields, and Gaussian noise. ACDC was not used to train the checkpoint.
- Smoke-test findings on CPU.
  - Running `SliceInferer(roi_size=(256, 256), spatial_dim=2)` with `ScaleIntensityd` on `patient001` ED produced LV Dice `0.948`, MYO Dice `0.847`, RV Dice `0.866`.
  - Five-patient ED vs ES probe showed sharp ES RV degradation (`patient001` `0.866 -> 0.681`, `patient025` `0.939 -> 0.621`, `patient050` `0.821 -> 0.472`).
  - High-resolution oversized volume `patient057` (`(428, 512, 8)`, `0.703` mm in-plane spacing) degraded to LV Dice `0.776`, MYO `0.586`, RV `0.522` under default `SliceInferer` `256x256` windowing.

## 5. Compute constraints, unavailable services, and blockers

- Compute strategy. CPU inference takes under 1 second per 3D ED/ES volume on Ryzen 9 270, so full 150-patient evaluation and 4-view dihedral TTA experiments are feasible locally without cloud GPUs.
- External datasets. The M&Ms dataset (`www.ub.edu/mnms`) is not present locally and requires manual registration and a data-access agreement with Universitat de Barcelona. CardioQuant will support an optional M&Ms manifest/reader with clear failure messaging when unmounted, while grounding all primary experiments on the uncontaminated ACDC cohort split strictly by patient (`training/` `100` patients as dev/calibration, `testing/` `50` patients as held-out evaluation).
- Unavailable environment tools. Google Cloud Developer MCP, Harness, and Neo4j are unavailable per session configuration and are not dependencies of CardioQuant.
