# Implementation plan

1. **Package scaffold and configuration (`pyproject.toml`, `configs/`, `cardioquant/types.py`).**
   - Exit check: editable install (`uv pip install -e .`) succeeds and `pytest` collects an empty suite cleanly.
2. **Data I/O and preprocessing (`cardioquant/io/`, `cardioquant/preprocessing/`).**
   - Build NIfTI reader/writer, ACDC manifest generator (patient-level `dev`/`test` split, zero leakage), label remapping, and reversible in-plane FOV normalizer.
   - Exit check: unit tests pass on synthetic NIfTI files and `scripts/build_manifest.py` verifies all 150 ACDC patients with zero missing volumes.
3. **Model loader and baseline inference (`cardioquant/models/`, `cardioquant/inference/`).**
   - Implement SHA-256-verified MONAI bundle loader, baseline `SliceInferer`, and 4-view dihedral TTA uncertainty estimator.
   - Exit check: baseline inference on `patient001` reproduces `LV ~0.948`, `MYO ~0.847`, `RV ~0.866`, saves geometry-matched NIfTI masks, and generates QA overlay PNGs.
4. **Physical quantification (`cardioquant/quantification/`).**
   - Implement Simpson's rule EDV, ESV, SV, EF, and LVM (`1.05 g/mL`) with physical spacing.
   - Exit check: unit tests verify exact volume/EF/mass recovery on synthetic geometric cylinder/annulus phantoms at anisotropic spacing (`1.5 x 1.5 x 10.0 mm`).
5. **Measurement-aware quality control (`cardioquant/quality_control/`).**
   - Implement anatomical/topological checks, ED-ES myocardial mass conservation, physiological bounds, uncertainty features, and dev-calibrated MA-QC classifier.
   - Exit check: unit tests prove MA-QC detects seeded corrupted masks (empty mask, swapped/disconnected island, mass conservation break) and passes clean phantoms.
6. **Evaluation harness, baseline run, and ablations (`cardioquant/evaluation/`, `scripts/`).**
   - Run full baseline inference + 4-view TTA on `dev` (100 patients) and locked `test` (50 patients), fit MA-QC strictly on `dev` (5-fold CV check), run FOV-normalization ablation, and save machine-readable CSV/JSON results + figures.
   - Exit check: all outputs live under `outputs/` (untracked) or `paper/generated/` (verified figures/tables generated directly from saved CSV/JSON).
7. **CLI, Streamlit demo app, and CI (`cardioquant/cli.py`, `cardioquant/app.py`, `.github/workflows/ci.yml`).**
   - Test all CLI subcommands end-to-end on `examples/` synthetic study and ACDC sample, verify Streamlit app loads without runtime/console errors.
8. **Publication and independent release audit (`paper/`, `README.md`, `REPRODUCIBILITY.md`, `CITATION.cff`).**
   - Populate paper tables/figures strictly from evaluation outputs, run `ruff`, `pytest`, clean install check, and independent verifier audit.
