# CardioQuant architecture

## 1. Design principles

CardioQuant separates boundary I/O and MONAI framework adapters from pure scientific computation:
- System boundaries (`io`, `models`, `cli`) validate inputs, verify checkpoint SHA-256 hashes, normalize label conventions, and parse NIfTI headers into typed domain objects.
- Core scientific modules (`quantification`, `quality_control`, `evaluation`) operate purely on NumPy arrays and typed metadata records without PyTorch or disk dependencies.
- Physical geometry (`spacing_mm`, `affine`, `axis_codes`) is preserved end to end; masks are never resampled with continuous interpolation.

## 2. Canonical label and coordinate contract

- **Canonical label map (`LabelId`):** `0 = background`, `1 = lv_pool`, `2 = myocardium`, `3 = rv_pool`. This matches `ventricular_short_axis_3label` v0.3.5 `configs/metadata.json`.
- **Dataset-boundary remapping:** ACDC masks (`1=RV, 2=MYO, 3=LV`) are mapped at `io/acdc.py` load time to canonical IDs and optionally exported back when requested.
- **Coordinate order:** 3D volumes are kept as `(H, W, S)` in native NIfTI orientation (`('L', 'P', 'S')` verified for ACDC) with `spacing_mm = (dx, dy, dz)`. No through-plane (`dz`) resampling is performed.

## 3. Data-flow diagram

```mermaid
flowchart LR
    A["NIfTI + Info.cfg<br/>(ACDC / User input)"] --> B["cardioquant.io<br/>Manifest, label remap, validation"]
    B --> C["cardioquant.preprocessing<br/>Intensity scale, optional FOV norm"]
    C --> D["cardioquant.models<br/>MONAI UNet v0.3.5 + SHA256"]
    D --> E["cardioquant.inference<br/>SliceInferer + 4-view dihedral TTA"]
    E --> F["cardioquant.quantification<br/>Simpson EDV, ESV, EF, LVM"]
    E --> G["cardioquant.quality_control<br/>MA-QC: topology + mass + TTA"]
    F --> G
    F --> H["cardioquant.evaluation<br/>Dice, HD95, ASSD, BA, AUROC"]
    G --> H
    F --> I["cardioquant.reporting & viz<br/>NIfTI, JSON/CSV, QA PNGs, UI"]
    G --> I
```

## 4. Module boundaries and core schemas

1. `cardioquant.types`: `LabelId`, `CardiacVolume`, `PatientStudy`, `InferenceOutput`, `PhaseQuantification`, `StudyQuantification`, `QualityCheckItem`, `QualityReport`.
2. `cardioquant.io`: `load_nifti_volume`, `save_nifti_mask`, `discover_acdc_patients`, `build_acdc_manifest`, `remap_acdc_to_canonical`, `check_mnms_directory`.
3. `cardioquant.preprocessing`: `scale_intensity_minmax`, `prepare_slice_batch`, `FOVNormalizer` (reversible in-plane padding/resampling to target pixel spacing and 256x256 canvas with nearest-neighbor mask restoration).
4. `cardioquant.models`: `load_monai_bundle_model` (reads `configs/inference.json` network definition, verifies `models/model.pt` SHA-256, loads weights on CPU/GPU).
5. `cardioquant.inference`: `predict_volume` (exact MONAI `SliceInferer` baseline and optional 4-view dihedral TTA producing softmax probabilities, predictive entropy, margin uncertainty, and TTA Dice disagreement).
6. `cardioquant.quantification`: `compute_phase_measurements`, `compute_study_measurements` (Simpson's disc summation using `dx * dy * dz`, myocardial mass `volume_ml * 1.05`).
7. `cardioquant.quality_control`: `extract_qc_features`, `score_study_qc` (interpretable topology/anatomy rules, ED-ES myocardial mass conservation, physiological bounds, TTA/entropy uncertainty, plus calibrated MA-QC logistic risk score fitted strictly on `dev`).
8. `cardioquant.evaluation`: `compute_segmentation_metrics`, `compute_clinical_agreement`, `compute_qc_discrimination`, `bootstrap_ci`.
9. `cardioquant.visualization` and `cardioquant.reporting`: overlay rendering, Bland-Altman/risk-coverage plots, failure gallery, JSON/CSV serialization.
10. `cardioquant.cli` and `cardioquant.app`: Typer CLI (`infer`, `quantify`, `evaluate`, `report`, `manifest`) and Streamlit local inspection UI.

## 5. Configuration, testing, and risk register

- **Config strategy:** Versioned YAML/JSON files in `configs/` (`baseline.yaml`, `ma_qc.yaml`, `fov_norm_ablation.yaml`) validated via Pydantic.
- **Test strategy:** Synthetic geometric phantom fixtures (exact ellipsoidal/annular LV, MYO, RV phantoms with known analytical volumes and EF) for deterministic unit/integration tests, plus non-destructive smoke tests on local bundle + sample NIfTI.
- **Key risks and mitigations:**
  - *Label inversion:* Tested at `io` boundary and asserted in `test_io_acdc.py`.
  - *Data leakage:* Enforced by `manifest` split tags (`dev` vs `test` at patient ID level) and verified by unit test.
  - *Oversized high-res FOV (`>256` px):* Explicitly benchmarked in the FOV-normalization ablation against raw `SliceInferer`.
  - *CPU runtime:* Measured `<1 s` per volume baseline (`~4 s` with 4-view TTA); full 50-patient test TTA run takes ~3.5 minutes.
