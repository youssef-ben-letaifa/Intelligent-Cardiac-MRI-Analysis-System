# Reproducibility guide

## 1. Tested environment

- **Operating system.** Windows 11 Home Single Language (10.0.26300, 64-bit) with Git Bash and PowerShell
- **Hardware.** AMD Ryzen 9 270 (8 cores, 16 threads), 31.26 GB RAM, CPU execution
- **Rust toolchain.** `rustc 1.100.0`, `cargo 1.100.0` (`stable-x86_64-pc-windows-msvc`)
- **Python (weight export & reference scripts).** CPython 3.11.9, `monai==1.6.2`, `torch==2.15.0` (CPU), `nibabel==5.5.0`, `scipy==1.17.1`, `numpy==2.4.6`, `pandas==3.1.2`, `scikit-learn==1.9.1`, `pytest==9.2.0`, `ruff==0.17.7`

## 2. Pretrained model verification

- **Bundle.** `ventricular_short_axis_3label` version `0.3.5` (`https://huggingface.co/MONAI/ventricular_short_axis_3label/tree/0.3.5`)
- **Checksums.**
  - `models/model.pt`: `464ca796028831f6c9e2b1cdaebe9af002fc1d7f494f7a89a63f2079e38837a1`
  - `models/model.ts`: `27d5532401fa6c1883872fa21635adbb7615981e7f385d0c58dd75b355e340b3`
  - `models/model.safetensors` (exported locally via `scripts/export_weights.py`): `98b2a0b1867a19882a8326e48c9480fc06f481b0e847543a23f8ca40c88a8ae4`

## 3. Exact regeneration commands

1. Download/verify the MONAI bundle, export `model.safetensors`, and build the release binary:
   ```bash
   ./run.sh setup
   ```
2. Run Rust Clippy (`-D warnings`), Rust release tests, and Python unit/smoke tests:
   ```bash
   ./run.sh test
   ```
3. Run the held-out ACDC evaluations in Rust:
   ```bash
   ./run.sh evaluate --split test --mode tta4 --fov-normalize off --output-dir outputs/rust_eval_tta4_off
   ./run.sh evaluate --split test --mode tta4 --fov-normalize auto --clean-topology --output-dir outputs/rust_eval_tta4_auto_clean
   ./run.sh evaluate --split test --mode tta8 --fov-normalize auto --clean-topology --output-dir outputs/rust_eval_tta8_auto_clean
   ```
4. Start the native Web UI:
   ```bash
   ./run.sh ui
   ```
