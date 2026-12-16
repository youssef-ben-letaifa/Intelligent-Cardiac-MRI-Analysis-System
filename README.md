# CardioQuant

Native Rust (`cardioquant-rs`) cardiac MRI segmentation, 3D/4D physical quantification, and Measurement-Aware Quality Control (MA-QC) anchored on the MONAI `ventricular_short_axis_3label` v0.3.5 Residual U-Net. Everything builds and runs through [`run.sh`](run.sh).

> **Research disclaimer.** CardioQuant is non-diagnostic research software. It is not a certified medical device and must not be used for clinical decision making.

## What is new in CardioQuant-RS

- **Pure-Rust inference and NIfTI engine (`src/`).** Native NIfTI-1 `.nii` / `.nii.gz` parser and writer, adaptive 2D FOV normalization, parallel Residual U-Net inference (`safetensors` + `matrixmultiply` + `rayon`) with 100.00% voxel parity against PyTorch `SliceInferer`, physical Simpson's rule quantification, MA-QC scoring, PNG QA rendering, and an embedded `axum` Web UI (`web/index.html`).
- **8-view full D4 dihedral TTA (`tta8`) + 3D topology cleanup (`--clean-topology`).** Evaluates all 8 dihedral symmetries (`identity`, flips, `90/180/270` rotations, transposes), removes disconnected 3D islands below 15% of structure volume while keeping the raw mask for honest MA-QC scoring, and triggers FOV normalization automatically (`--fov-normalize auto`) when matrix size exceeds `256` px or pixel spacing is `< 1.0` mm.
- **Full-cycle 4D cine quantification (`report-4d` & Web UI).** Segments all cardiac frames in parallel (`patient101` 30-frame 4D volume), auto-detects ED and ES frames from the `V(t)` curve, and reports myocardial mass coefficient of variation (`LVM CV%`), peak ejection rate (`PER`), and peak filling rate (`PFR`).
- **Single entrypoint (`./run.sh`).** Handles setup, building, testing, CLI inference/evaluation, and launching the Web UI.

## Measured highlights on held-out ACDC test (n = 50 patients)

All metrics below were measured on `ACDC database/testing/` (`patient101` through `patient150`), with MA-QC weights calibrated strictly on `ACDC database/training/` (`n = 100`):

- **Rust vs PyTorch baseline parity.** Verified `100.0000%` voxel agreement on `synthetic_study` ED, `patient001` ED, and `patient057` ED.
- **Pipeline progression on ACDC `test` (`n = 50`):**
  - Baseline 1-view (`SliceInferer`): LV EF MAE `7.08%`, LoA `[-18.7, +5.5]%`, mean Dice `0.880`.
  - `tta4` (`fov=off`): LV EF MAE `6.69%`, LoA `[-17.2, +4.9]%`, mean Dice `0.888`, `calibrated_ma_qc` AUROC `0.798` (`rule_ma_qc` `0.780`, confidence `0.778`), runtime `76.8s` on Ryzen 9 270 CPU.
  - `tta4` + `fov=auto` + `--clean-topology`: LV EF MAE `6.42%`, LoA `[-16.6, +4.8]%`, mean Dice `0.889`, HD95 `6.34 mm`, `calibrated_ma_qc` AUROC `0.842`, runtime `77.9s`.
  - `tta8` + `fov=auto` + `--clean-topology`: mean Dice `0.890`, HD95 `6.29 mm`, LV EF MAE `6.65%`, zero-shot `rule_ma_qc` AUROC `0.884` (`calibrated_ma_qc` `0.813`, confidence `0.788`), runtime `114.9s`.
- **Selective 2D FOV normalization.** Across all 6 oversized ACDC studies (`>256` px), reversible resampling to `1.5` mm/px raises mean Dice from `0.853` to `0.904` (`patient057` at `428x512`, `0.703` mm/px rises `0.573 -> 0.884`).
- **4D full-cycle cine (`patient101`, 30 frames).** Auto-detected `ED = F2`, `ES = F13`, `LV EF = 25.7%`, and cross-cycle myocardial mass stability `LVM CV = 1.69%`.

## Quick start via `./run.sh`

Prerequisites: Rust toolchain (`rustc` + `cargo`), Git Bash (on Windows) or `/bin/bash` (on Linux/macOS), and Python 3.10+ once for downloading/exporting the MONAI weights.

- **Linux / macOS / Git Bash:** run `./run.sh <command>` directly.
- **Windows PowerShell or Command Prompt:** Windows cannot execute `.sh` files directly without Git Bash (and `C:\Windows\System32\bash.exe` fails if WSL has no installed distro). Use Git Bash or the included `.\run.cmd <command>` launcher:
  ```powershell
  .\run.cmd setup
  .\run.cmd ui
  ```

1. Download the pinned MONAI bundle (`SHA-256` verified), export `model.safetensors`, and compile the Rust release binary:

```bash
./run.sh setup
```

2. Run the native Rust Web UI (3D ED/ES pairs, 4D cine `V(t)` playback, slice/contrast/opacity sliders, MA-QC table, NIfTI + JSON export):

```bash
./run.sh ui
```

Open `http://127.0.0.1:8080` in your browser.

3. Run CLI workflows through `./run.sh`:

```bash
./run.sh report                                                  # ED/ES synthetic phantom report + PNG + NIfTI
./run.sh report-4d "ACDC database/testing/patient101/patient101_4d.nii.gz" patient101
./run.sh evaluate --split test --mode tta8 --fov-normalize auto --clean-topology
./run.sh test                                                    # clippy (-D warnings), cargo test, pytest
```

## Upstream attribution vs original contribution

- **Upstream baseline.** Network architecture and weights come unchanged from MONAI Model Zoo `ventricular_short_axis_3label` (`v0.3.5`, MIT License, Eric Kerfoot, King's College London, trained on `9,095` unreleased KCL short-axis slices).
- **Original contribution.** Native Rust inference/NIfTI runtime, dataset-boundary label reconciliation (`ACDC 1=RV, 3=LV` to canonical `1=LV, 3=RV`), adaptive reversible 2D FOV normalization, 4-view and 8-view dihedral TTA uncertainty, 3D connected-component topology cleanup, full-cycle 4D cine quantification, **Measurement-Aware Quality Control (MA-QC)**, patient-level evaluation, and the embedded `axum` Web UI.

## Repository layout

```text
cardioquant/
  Cargo.toml              # Native Rust crate (cardioquant-rs)
  run.sh                  # Unified setup, build, test, CLI, and Web UI runner
  src/                    # Rust engine: unet, nifti, acdc, preprocess, inference, quantification, quality_control, evaluation, viz, server, cli
  web/index.html          # Embedded interactive 3D/4D Web UI
  cardioquant/            # Reference Python package and experiment scripts
  configs/                # Versioned configs and dev-calibrated MA-QC weights
  scripts/                # MONAI download, safetensors export, manifest, experiments
  tests/                  # Rust integration tests + Python unit/smoke tests
  examples/               # Redistributable synthetic NIfTI phantom study
  docs/                   # Architecture, discovery, provenance, CLI, troubleshooting
  MODEL_CARD.md           # Upstream model provenance, SHA-256, and limitations
  DATA_CARD.md            # ACDC and M&Ms split/license governance
  REPRODUCIBILITY.md      # Exact environment and regeneration instructions
  THIRD_PARTY_NOTICES.md  # Software, weight, and dataset attributions
  CITATION.cff            # Citation metadata
```

Note: `ACDC database/`, `artifacts/`, `outputs/`, `paper/`, and `target/` are excluded from Git by `.gitignore`.
