# Troubleshooting

## `./run.sh` fails or will not open on Windows

Windows PowerShell, Command Prompt, and File Explorer cannot execute `.sh` shell scripts directly, and `C:\Windows\System32\bash.exe` fails if WSL has no installed distribution.

- **In PowerShell or Command Prompt:** use `.\run.cmd <command>` (for example `.\run.cmd ui` or `.\run.cmd setup`), which routes directly to Git Bash.
- **In Git Bash:** run `./run.sh <command>` directly.

## Pretrained bundle or `model.safetensors` missing

Run setup to download, verify SHA-256, export `model.safetensors`, and build the release binary:

```bash
./run.sh setup
```

If an earlier download was corrupted, delete `artifacts/pretrained/ventricular_short_axis_3label` and rerun `./run.sh setup` (or `python scripts/download_model.py` followed by `python scripts/export_weights.py`).

## ACDC or M&Ms dataset errors

- `Missing ACDC Info.cfg` or `No patient directories found`: verify `--dataset-root` points to the directory containing `training/` and `testing/` patient folders.
- `M&Ms directory not found`: M&Ms is not redistributed with CardioQuant and requires completing registration and a data-access agreement at `https://www.ub.edu/mnms/`.

## Label mismatch when viewing masks in external tools

CardioQuant uses MONAI canonical labels (`1 = LV`, `2 = MYO`, `3 = RV`) by default. Pass `--acdc-labels` to `./run.sh infer` when comparing directly against raw ACDC `_gt.nii.gz` files (`1 = RV`, `2 = MYO`, `3 = LV`).
