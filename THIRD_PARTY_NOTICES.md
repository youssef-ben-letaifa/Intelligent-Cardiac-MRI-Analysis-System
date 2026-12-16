# Third-party notices

CardioQuant depends on and integrates the following third-party software, pretrained models, and datasets:

1. **MONAI `ventricular_short_axis_3label` bundle (v0.3.5)**
   - Author: Eric Kerfoot, King's College London (`Copyright (c) 2022 Eric Kerfoot`)
   - Source: `https://huggingface.co/MONAI/ventricular_short_axis_3label/tree/0.3.5`
   - License: MIT License (bundled in `artifacts/pretrained/ventricular_short_axis_3label/LICENSE` when downloaded)

2. **MONAI (Medical Open Network for AI)**
   - Source: `https://github.com/Project-MONAI/MONAI`
   - License: Apache License 2.0

3. **ACDC Dataset (Automated Cardiac Diagnosis Challenge)**
   - Source: `https://www.creatis.insa-lyon.fr/Challenge/acdc/`
   - License: CC BY-NC-SA 4.0 (strictly non-commercial research; dataset files are excluded from this repository)
   - Citation: Bernard et al., IEEE TMI 2018 (`https://doi.org/10.1109/TMI.2018.2837502`)

4. **Rust crates (`Cargo.toml`)**
   - `axum`, `tokio`, `safetensors`, `matrixmultiply`, `rayon`, `flate2`, `png`, `clap`, `serde`, `serde_json`, `sha2`, `byteorder`, `anyhow` (MIT / Apache-2.0).

5. **Scientific Python ecosystem (reference & weight export helpers)**
   - PyTorch (BSD-3-Clause), NiBabel (MIT), SimpleITK (Apache-2.0), NumPy (BSD-3-Clause), SciPy (BSD-3-Clause), pandas (BSD-3-Clause), scikit-learn (BSD-3-Clause), Matplotlib (PSF-based), Pydantic (MIT), Typer (MIT).
