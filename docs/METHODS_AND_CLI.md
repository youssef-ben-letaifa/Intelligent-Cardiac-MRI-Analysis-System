# Methods and CLI reference

All commands execute through `./run.sh` (which builds and invokes the native Rust binary `target/release/cardioquant`).

## 1. Label reconciliation

MONAI `ventricular_short_axis_3label` v0.3.5 outputs `0 = background`, `1 = lv_pool`, `2 = myocardium`, `3 = rv_pool`. ACDC ground-truth masks encode `1 = RV`, `2 = myocardium`, `3 = LV`. `src/acdc.rs` (and `cardioquant/io/acdc.py`) converts ACDC masks to canonical `{0, 1, 2, 3}` at load time.

## 2. Inference modes, adaptive FOV, and topology cleanup

- `baseline`. Reproduces MONAI `configs/inference.json` using per-volume min-max normalization to `[0, 1]` and symmetric-padded 2D `256x256` sliding-window inference (`step = 192`).
- `tta4` and `tta8`. Evaluates 4-view (`identity`, `flip_h`, `flip_v`, `rot90`) or full 8-view D4 dihedral symmetries, inverts probabilities back to native geometry, averages softmax probabilities, and computes normalized Shannon entropy and per-structure TTA Dice disagreement.
- `--fov-normalize auto | off | force`. In `auto` mode, slices with matrix dimensions `> 256` or in-plane spacing `< 1.0` mm/px are resampled in-plane to `1.5` mm/px and fitted to `256x256`, preserving native slice thickness `dz`, and probabilities are restored before `argmax`.
- `--clean-topology`. Removes disconnected 3D 6-connected islands smaller than `15%` of total structure volume from the exported mask while retaining `raw_mask` for honest MA-QC scoring.

## 3. Physical 3D and 4D quantification

Volumes use Simpson's disc summation over native spacing `(dx, dy, dz)`:

`volume_ml = voxel_count * dx * dy * dz / 1000.0`

Ejection fraction is `EF = ((EDV - ESV) / EDV) * 100`, and myocardial mass uses `1.05` g/mL. For 4D cine stacks (`report-4d`), CardioQuant segments every cardiac frame in parallel, auto-detects ED (max LV volume) and ES (min LV volume), and computes myocardial mass CV%, peak ejection rate (`PER`), and peak filling rate (`PFR`).

## 4. Runner commands (`./run.sh`)

- `./run.sh setup`: download/verify MONAI weights, export `model.safetensors`, build Rust release binary.
- `./run.sh test`: run `cargo clippy --all-targets -- -D warnings`, `cargo test --release`, and `pytest`.
- `./run.sh ui [port]`: start the embedded `axum` Web UI (default `http://127.0.0.1:8080`).
- `./run.sh report [ed.nii.gz] [es.nii.gz] [patient_id]`: run 3D ED/ES segmentation, MA-QC, NIfTI masks, JSON report, and PNG QA overlay.
- `./run.sh report-4d <4d.nii.gz> [patient_id]`: run full-cycle 4D cine quantification.
- `./run.sh evaluate --split test --mode tta8 --fov-normalize auto --clean-topology`: benchmark ACDC splits.
- `./run.sh infer ...`, `./run.sh quantify ...`, `./run.sh manifest ...`: direct Rust CLI subcommands.
