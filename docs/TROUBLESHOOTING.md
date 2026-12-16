# Troubleshooting

## Pretrained bundle missing or checksum mismatch

Run:

```bash
python scripts/download_model.py --bundle-dir artifacts/pretrained
```

If an earlier download was corrupted, delete `artifacts/pretrained/ventricular_short_axis_3label` and rerun the script to verify the pinned SHA-256 checksums.

## ACDC or M&Ms dataset errors

- `Missing ACDC Info.cfg` or `No patient directories found`: verify `--dataset-root` points to the directory containing `training/` and `testing/` patient folders.
- `M&Ms directory not found`: M&Ms is not redistributed with CardioQuant and requires completing the registration and data-access agreement at `https://www.ub.edu/mnms/`.

## Label mismatch when viewing masks in external tools

CardioQuant saves masks using MONAI canonical labels (`1 = LV`, `2 = MYO`, `3 = RV`) by default. Pass `--acdc-labels` to `cardioquant infer` when comparing directly against raw ACDC `_gt.nii.gz` files (`1 = RV`, `2 = MYO`, `3 = LV`).
