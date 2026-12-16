# CardioQuant architecture

## 1. Design principles

CardioQuant separates boundary I/O and model weight verification from pure scientific computation across both its primary native Rust engine (`src/`, binary `cardioquant-rs`) and its reference Python research package (`cardioquant/`):

- **Boundary discipline.** NIfTI-1 binary readers/writers (`src/nifti.rs`, `cardioquant/io/nifti.py`), dataset label mappers (`src/acdc.rs`, `cardioquant/io/acdc.py`), and SHA-256 weight loaders (`src/unet.rs`, `cardioquant/models/monai_bundle.py`) validate shapes, spacings, affines, and checksums at load time.
- **Canonical label and coordinate contract.** Internal labels are fixed to `0 = background`, `1 = lv_pool`, `2 = myocardium`, `3 = rv_pool`, matching `ventricular_short_axis_3label` v0.3.5 `configs/metadata.json`. ACDC labels (`1 = RV`, `2 = MYO`, `3 = LV`) are remapped at the reader boundary. Volumes retain native NIfTI `(H, W, S)` axes and anisotropic spacing `(dx, dy, dz)` without through-plane resampling.
- **Zero-interpolation label safety.** Continuous bilinear interpolation is applied only to normalized images and continuous 4-channel softmax probability tensors, never to integer masks.

## 2. System data-flow diagram

```mermaid
flowchart LR
    A["3D/4D NIfTI + Info.cfg<br/>(ACDC or user upload)"] --> B["Boundary I/O &amp; Label Remap<br/>src/nifti.rs &amp; src/acdc.rs"]
    B --> C["Intensity &amp; Adaptive FOV<br/>src/preprocess.rs (auto &gt;256px or &lt;1mm)"]
    C --> D["MONAI Residual U-Net<br/>src/unet.rs (safetensors + SHA-256)"]
    D --> E["Dihedral TTA (1/4/8 views) &amp; Topo Clean<br/>src/inference.rs"]
    E --> F["3D &amp; 4D Simpson Quantification<br/>src/quantification.rs (EDV, ESV, EF, LVM, V(t))"]
    E --> G["Measurement-Aware QC (MA-QC)<br/>src/quality_control.rs"]
    F --> G
    F --> H["3D Anisotropic Evaluation<br/>src/evaluation.rs (Dice, HD95, ASSD, BA, AUROC)"]
    G --> H
    F --> I["CLI, QA PNG, JSON &amp; Axum Web UI<br/>src/main.rs, src/viz.rs, src/server.rs"]
    G --> I
```

## 3. Native Rust engine (`src/` and `web/`)

1. `src/types.rs`: Core structs and enums (`LabelId`, `InferenceMode::{Baseline, Tta4, Tta8}`, `FovMode::{Off, Auto, Force}`, `Volume3D`, `Volume4D`, `Mask3D`, `InferenceOutput`, `StudyQuantification`, `Cine4DQuantification`, `QualityReport`).
2. `src/nifti.rs`: Pure-Rust NIfTI-1 `.nii` / `.nii.gz` parser and gzipped writer supporting sform/qform quaternions, slope/intercept scaling, and 3D/4D frames.
3. `src/acdc.rs`: ACDC `Info.cfg` parser, patient-level `dev`/`test` split manifest builder, and canonical `1 <-> 3` label mapping.
4. `src/preprocess.rs`: Per-volume min-max scaling to `[0, 1]` and reversible 2D in-plane bilinear resampling to `1.5` mm/px (`256x256` canvas) triggered automatically in `auto` mode for oversized or sub-millimeter scans.
5. `src/unet.rs`: Native `safetensors` loader with SHA-256 verification and pure-Rust 2D Residual U-Net (`Conv2d` via `im2col` + `matrixmultiply::sgemm`, `InstanceNorm2d`, `PReLU`, `ConvTranspose2d`, and symmetric-padded sliding-window `SliceInferer` parallelized across slices via `rayon`).
6. `src/inference.rs`: Parallel `D4` dihedral TTA (`1`, `4`, or `8` views), normalized Shannon entropy, structure-wise TTA Dice disagreement, 4D cine frame batching, and 6-connected 3D island cleanup (`clean_mask_topology`, preserving `raw_mask` for MA-QC).
7. `src/quantification.rs`: Physical Simpson's disc summation (`EDV`, `ESV`, `SV`, `EF`, `LVM` at `1.05 g/mL`) and 4D cycle metrics (auto ED/ES detection, `LVM CV%`, `PER`, `PFR`).
8. `src/quality_control.rs`: Ground-truth-free anatomical, topological, cross-phase mass conservation, and uncertainty feature extractor, unsupervised rule risk score, and JSON-loaded dev-calibrated logistic scorer (`configs/ma_qc_weights.json`).
9. `src/evaluation.rs`: 3D volumetric Dice, Felzenszwalb-Huttenlocher exact anisotropic 3D Euclidean distance transform (`HD95`, `ASSD`, `SurfaceDice@2mm`), Bland-Altman limits of agreement, and Mann-Whitney U ROC-AUC.
10. `src/viz.rs`, `src/server.rs`, `web/index.html`, `src/main.rs`: Pure-Rust RGB PNG QA renderer, embedded `axum` REST/multipart server + HTML5 Canvas 3D/4D dashboard, and `clap` CLI invoked through `run.sh` / `run.cmd`.

## 4. Reference Python package (`cardioquant/`) and test strategy

- `cardioquant/` mirrors the core pipeline in Python (`io`, `preprocessing`, `models`, `inference`, `quantification`, `quality_control`, `evaluation`, `visualization`, `reporting`, `cli.py`, `app.py`) and powers experiment orchestration ([scripts/run_experiments.py](../scripts/run_experiments.py)), model download ([scripts/download_model.py](../scripts/download_model.py)), and weight export ([scripts/export_weights.py](../scripts/export_weights.py)).
- **Test coverage:** [tests/rust_integration.rs](../tests/rust_integration.rs) (`6` Rust integration tests verifying NIfTI roundtrip, ACDC remapping, topology cleanup, MA-QC failure injection, 3D EDT metrics, and Rust U-Net inference) plus `17` Python tests across `tests/test_*.py` (`pytest`).
