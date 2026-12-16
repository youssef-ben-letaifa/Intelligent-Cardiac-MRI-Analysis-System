"""Create a small, legally redistributable synthetic cardiac MRI phantom study."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np


def _make_phantom_volume(
    lv_radius_px: float,
    myo_outer_px: float,
    rv_offset_x: float,
    rv_radius_px: float,
    shape: tuple[int, int, int] = (128, 128, 8),
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic short-axis cine MRI stack and canonical ground-truth mask."""
    h, w, s = shape
    yy, xx = np.ogrid[:h, :w]
    cy, cx = h / 2.0, w / 2.0

    img = np.full(shape, 15.0, dtype=np.float32)
    mask = np.zeros(shape, dtype=np.uint8)

    for z in range(1, s - 1):
        # Taper slightly at base/apex
        taper = 1.0 - 0.12 * abs(z - (s - 1) / 2.0) / max(1.0, s / 2.0)
        r_lv = lv_radius_px * taper
        r_myo = myo_outer_px * taper
        r_rv = rv_radius_px * taper

        dist_lv = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        dist_rv = np.sqrt((yy - cy) ** 2 + (xx - (cx + rv_offset_x)) ** 2)

        lv_mask = dist_lv <= r_lv
        myo_mask = (dist_lv > r_lv) & (dist_lv <= r_myo)
        rv_mask = (dist_rv <= r_rv) & (dist_lv > r_myo)

        sl_img = img[:, :, z]
        sl_img[myo_mask] = 95.0
        sl_img[lv_mask] = 220.0
        sl_img[rv_mask] = 195.0
        img[:, :, z] = sl_img

        sl_mask = mask[:, :, z]
        sl_mask[lv_mask] = 1
        sl_mask[myo_mask] = 2
        sl_mask[rv_mask] = 3
        mask[:, :, z] = sl_mask

    rng = np.random.default_rng(42)
    img = np.clip(img + rng.normal(0.0, 4.0, size=shape), 0.0, 255.0).astype(np.float32)
    return img, mask


def main() -> int:
    out_dir = Path("examples/synthetic_study")
    out_dir.mkdir(parents=True, exist_ok=True)
    affine = np.diag([-1.5, -1.5, 10.0, 1.0])

    ed_img, ed_gt = _make_phantom_volume(
        lv_radius_px=16.0, myo_outer_px=23.0, rv_offset_x=25.0, rv_radius_px=13.0
    )
    es_img, es_gt = _make_phantom_volume(
        lv_radius_px=10.5, myo_outer_px=20.0, rv_offset_x=23.0, rv_radius_px=9.5
    )

    for name, arr, dtype in [
        ("patient_syn_ed.nii.gz", ed_img, np.float32),
        ("patient_syn_ed_gt.nii.gz", ed_gt, np.uint8),
        ("patient_syn_es.nii.gz", es_img, np.float32),
        ("patient_syn_es_gt.nii.gz", es_gt, np.uint8),
    ]:
        nii = nib.Nifti1Image(arr.astype(dtype), affine=affine)
        nii.header.set_zooms((1.5, 1.5, 10.0))
        nib.save(nii, str(out_dir / name))

    print(f"Created synthetic example study in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
