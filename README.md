# CardioQuant

Reproducible cardiac MRI segmentation, physical quantification, and Measurement-Aware Quality Control (MA-QC) anchored on the MONAI `ventricular_short_axis_3label` v0.3.5 bundle.

> **Research disclaimer.** CardioQuant is non-diagnostic research software. It is not a certified medical device and must not be used for clinical decision making.

## Upstream attribution vs original contribution

- **Upstream baseline.** Segmentation weights and 2D Residual U-Net architecture come unchanged from MONAI Model Zoo `ventricular_short_axis_3label` (`v0.3.5`, MIT License, Eric Kerfoot, King's College London, trained on `9,095` unreleased KCL short-axis slices).
- **Original contribution.** CardioQuant adds dataset-boundary label reconciliation (`ACDC 1=RV, 3=LV` to canonical `1=LV, 3=RV`), reversible 2D in-plane FOV normalization for high-resolution oversized scans, physical Simpson's rule EDV/ESV/SV/EF/LVM computation, 4-view dihedral test-time augmentation (TTA) uncertainty, **Measurement-Aware Quality Control (MA-QC)** combining anatomical invariants and ED-ES myocardial mass conservation, patient-level evaluation tooling, a CLI, and a Streamlit review app.

## Measured highlights on held-out ACDC test (n = 50 patients)

All metrics below were measured on `ACDC database/testing/` (`patient101` through `patient150`) with MA-QC weights calibrated strictly on `ACDC database/training/` (`n = 100`).

- **Phase asymmetry under cross-centre domain shift (`tta4`).** ED `lv_pool` Dice is `0.959` (`95% CI: 0.951-0.965`) and `rv_pool` Dice is `0.922`, dropping at ES to `0.865` (`lv_pool`) and `0.821` (`rv_pool`). Systematic ES LV over-segmentation (`LV ESV` bias `+9.60` mL) induces `-6.15%` LV EF bias (`MAE = 6.69%`).
- **4-view dihedral TTA.** Improves mean Dice (`0.880 -> 0.888`), LV EF MAE (`7.08% -> 6.69%`), and RV EF MAE (`10.18% -> 8.66%`) over 1-view `SliceInferer`.
- **MA-QC failure detection.** `calibrated_ma_qc` reaches `AUROC = 0.798` (`AUPRC = 0.914`) vs `0.778` for softmax confidence; `PASS` studies (`n = 9`) show LV EF MAE `3.21%` (Bland-Altman LoA `[-11.3, +5.4]%` vs `[-17.2, +4.9]%` unfiltered). Zero-shot `rule_ma_qc` achieves higher rank correlation with structural failure (`Spearman rho = 0.527` vs `0.272` for confidence).
- **Selective 2D FOV normalization.** Across all 6 oversized ACDC studies (`>256` px; 5 in `dev`, 1 in `test`), reversible in-plane resampling to `1.5` mm/px increases mean Dice from `0.853` to `0.904` (`5` `dev` oversized studies improve `0.841 -> 0.903`, driven by `patient057` improving `0.573 -> 0.884`).

## Installation

Create a Python 3.11 virtual environment and install CardioQuant:

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/Scripts/python.exe -e ".[dev,app]"
```

Download and verify the pinned MONAI bundle (`SHA-256` checked):

```bash
python scripts/download_model.py --bundle-dir artifacts/pretrained
```

## Quick start

Run end-to-end segmentation, physical quantification, MA-QC, and QA overlay generation on the included synthetic phantom study:

```bash
cardioquant report \
  --ed examples/synthetic_study/patient_syn_ed.nii.gz \
  --es examples/synthetic_study/patient_syn_es.nii.gz \
  --output-dir outputs/syn_demo \
  --patient-id syn_001 \
  --calibrator-json configs/ma_qc_weights.json
```

Launch the interactive local review UI:

```bash
streamlit run cardioquant/app.py
```

## Repository layout

```text
cardioquant/
  io/              # NIfTI geometry, ACDC label remap, leak-free manifests
  preprocessing/   # Min-max scaling and reversible 2D in-plane FOV normalizer
  models/          # SHA-256-verified MONAI bundle loader
  inference/       # Baseline SliceInferer and 4-view dihedral TTA
  quantification/  # Physical Simpson's rule EDV, ESV, SV, EF, LVM (1.05 g/mL)
  quality_control/ # MA-QC invariants, uncertainty features, dev calibrator
  evaluation/      # Dice, HD95, ASSD, Surface Dice, Bland-Altman, AUROC
  visualization/   # QA overlays, Bland-Altman, risk-coverage, failure gallery
  reporting/       # JSON and CSV report exporters
  cli.py           # Typer CLI (manifest, infer, quantify, report, evaluate)
  app.py           # Streamlit local inspection interface
configs/           # Versioned experiment configs and dev-calibrated QC weights
scripts/           # Model acquisition, manifest builder, experiment runner
tests/             # Unit, integration, and CLI smoke tests
examples/          # Synthetic NIfTI test study
docs/              # Discovery, provenance, architecture, methods, troubleshooting
paper/             # Research brief, manuscript draft, script-generated figures/CSVs
```

## Limitations and roadmap

- **Dataset scope.** Primary validation uses ACDC (`150` patients, single centre, Siemens scanners). M&Ms multi-vendor validation requires completing Universitat de Barcelona's data-access agreement (`DATA_CARD.md`).
- **2D slice-wise model.** End-systolic RV and hypertrophic LV cavities exhibit domain-shift error; CardioQuant audits and flags these cases rather than retraining the segmentation network.
- **Future work.** Multi-vendor M&Ms validation via `cardioquant.io.check_mnms_directory` and prospective test-time intensity calibration for extreme ES contrast shifts.

## Documentation and citations

- [Project discovery](docs/PROJECT_DISCOVERY.md), [Provenance & license audit](docs/PROVENANCE_AND_LICENSE_AUDIT.md), [Architecture](docs/ARCHITECTURE.md), [Methods & CLI](docs/METHODS_AND_CLI.md)
- [Model card](MODEL_CARD.md), [Data card](DATA_CARD.md), [Reproducibility guide](REPRODUCIBILITY.md), [Third-party notices](THIRD_PARTY_NOTICES.md), [Citation metadata](CITATION.cff)
