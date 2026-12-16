# Methods and CLI reference

## 1. Label reconciliation

MONAI `ventricular_short_axis_3label` v0.3.5 outputs `0 = background`, `1 = lv_pool`, `2 = myocardium`, `3 = rv_pool`. ACDC ground-truth masks encode `1 = RV`, `2 = myocardium`, `3 = LV`. `cardioquant.io.remap_acdc_to_canonical` converts ACDC labels to canonical `{0, 1, 2, 3}` at load time.

## 2. Inference modes

- `baseline`. Reproduces MONAI `configs/inference.json` using per-volume `ScaleIntensityd` min-max normalization to `[0, 1]` and `SliceInferer(roi_size=(256, 256), spatial_dim=2)`.
- `tta4`. Evaluates four dihedral transformations (`identity`, horizontal flip, vertical flip, 90-degree rotation) matching the bundle's `RandAxisFlipd` and `RandRotate90d` training augmentations, inverts probabilities back to native geometry, averages softmax probabilities, and computes voxelwise Shannon entropy and per-structure TTA Dice disagreement.
- `--fov-normalize`. Optional reversible 2D in-plane resampling to `1.5` mm/px and center pad/crop to `256x256`. Through-plane spacing (`dz`) is never altered. Softmax probability maps are restored to native resolution before `argmax`.

## 3. Physical quantification

Volumes use Simpson's disc summation over native physical spacing `(dx, dy, dz)`:

`volume_ml = voxel_count * dx * dy * dz / 1000.0`

Ejection fraction is `EF = ((EDV - ESV) / EDV) * 100`. Myocardial mass uses `myo_mass_g = myo_volume_ml * 1.05`. Basal and apical slices are integrated whenever segmented, without partial-slice interpolation.

## 4. Measurement-Aware Quality Control (MA-QC)

Without ground truth, MA-QC extracts:
- Topological and anatomical features: empty-structure presence, 3D extra connected components, out-of-component voxel fraction, interior slice dropout gaps, interior slice area jumps, and mid-ventricular LV-to-myocardium rim contact fraction.
- Cross-phase physical invariants: relative ED-to-ES myocardial mass discrepancy and physiological EF bounds (`0 < LVEF < 85%`, `-5 <= RVEF < 85%`).
- Predictive uncertainty: foreground-rim normalized entropy, margin uncertainty, and 4-view dihedral TTA disagreement.

Studies are assigned `PASS`, `REVIEW`, or `REJECT` using either zero-shot physics/TTA rules (`rule_ma_qc`) or logistic weights fitted strictly on ACDC `dev` (`configs/ma_qc_weights.json`).

## 5. CLI commands

- `cardioquant manifest --dataset-root "ACDC database" --output outputs/acdc_manifest.csv`
- `cardioquant infer --image <ed.nii.gz> --output-mask <mask.nii.gz> --mode tta4`
- `cardioquant quantify --ed-mask <ed_mask.nii.gz> --es-mask <es_mask.nii.gz>`
- `cardioquant report --ed <ed.nii.gz> --es <es.nii.gz> --output-dir <dir>`
- `cardioquant evaluate --dataset-root "ACDC database" --split test --mode tta4`
