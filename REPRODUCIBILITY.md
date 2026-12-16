# Reproducibility guide

## 1. Tested environment

- **Operating system.** Windows 11 Home Single Language (10.0.26300, 64-bit)
- **Hardware.** AMD Ryzen 9 270 (8 cores, 16 threads), 31.26 GB RAM, CPU execution (`torch==2.15.0` CPU)
- **Python.** CPython 3.11.9
- **Key package versions.** `monai==1.6.2`, `torch==2.15.0`, `nibabel==5.5.0`, `simpleitk==2.5.8`, `scipy==1.17.1`, `numpy==2.4.6`, `pandas==3.1.2`, `scikit-learn==1.9.1`, `matplotlib==3.11.2`, `pydantic==2.14.4`, `typer==0.29.3`, `pytest==9.2.0`, `ruff==0.17.7`
- **Deterministic seeds.** `StratifiedKFold(..., random_state=42)`, `LogisticRegression(..., random_state=42)`, `bootstrap_metric_ci(..., n_boot=2000, seed=42)`.

## 2. Pretrained model verification

- **Bundle.** `ventricular_short_axis_3label` version `0.3.5`
- **Source.** `https://huggingface.co/MONAI/ventricular_short_axis_3label/tree/0.3.5`
- **Checksums.**
  - `models/model.pt`: `464ca796028831f6c9e2b1cdaebe9af002fc1d7f494f7a89a63f2079e38837a1`
  - `models/model.ts`: `27d5532401fa6c1883872fa21635adbb7615981e7f385d0c58dd75b355e340b3`

## 3. Exact regeneration commands

1. Install environment and verify model:
   ```bash
   uv venv .venv --python 3.11
   uv pip install --python .venv/Scripts/python.exe -e ".[dev,app]"
   python scripts/download_model.py --bundle-dir artifacts/pretrained
   ```
2. Run lint and automated test suite:
   ```bash
   ruff check cardioquant tests scripts
   pytest -v
   ```
3. Build patient-level ACDC manifest (requires local `ACDC database/`):
   ```bash
   python scripts/build_manifest.py --dataset-root "ACDC database" --output outputs/acdc_manifest.csv
   ```
4. Reproduce all dev/test experiments, MA-QC calibration (`configs/ma_qc_weights.json`), CSV tables, and figures in `paper/generated/` (including `fig4_failure_gallery.png`, which is excluded from Git because it embeds ACDC MRI slices):
   ```bash
   python scripts/run_experiments.py
   ```
   Observed wall-clock time on Ryzen 9 270 CPU: `609.71` seconds (`10m 10s`).
