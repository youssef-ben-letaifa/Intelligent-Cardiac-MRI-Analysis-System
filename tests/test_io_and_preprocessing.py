"""Tests for NIfTI I/O, ACDC label mapping, split manifests, and FOV preprocessing."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from cardioquant.io import (
    check_alignment,
    check_mnms_directory,
    load_manifest_csv,
    load_nifti_volume,
    remap_acdc_to_canonical,
    remap_canonical_to_acdc,
    save_nifti_mask,
    write_manifest_csv,
)
from cardioquant.preprocessing import (
    fov_normalize_volume,
    invert_probabilities_from_fov,
    scale_intensity_minmax,
)
from cardioquant.types import LabelId, PatientStudyRecord


def test_nifti_roundtrip_preserves_affine_and_spacing(tmp_path: Path) -> None:
    arr = np.zeros((32, 40, 5), dtype=np.float32)
    arr[10:20, 12:25, 2] = 150.0
    affine = np.diag([-1.4, -1.4, 8.0, 1.0])
    in_path = tmp_path / "vol.nii.gz"
    img = nib.Nifti1Image(arr, affine=affine)
    img.header.set_zooms((1.4, 1.4, 8.0))
    nib.save(img, str(in_path))

    loaded, meta = load_nifti_volume(in_path)
    assert loaded.shape == (32, 40, 5)
    assert np.allclose(meta.spacing_mm, (1.4, 1.4, 8.0), atol=1e-4)
    assert meta.axis_codes == ("L", "P", "S")

    mask = (loaded > 0).astype(np.uint8)
    out_path = save_nifti_mask(mask, meta, tmp_path / "mask.nii.gz")
    mask_arr, mask_meta = load_nifti_volume(out_path)
    check_alignment(meta, mask_meta)
    assert np.array_equal(mask_arr.astype(np.uint8), mask)


def test_acdc_label_remapping_swaps_lv_and_rv() -> None:
    acdc_gt = np.array([[[0, 1, 2, 3]]], dtype=np.uint8)
    canonical = remap_acdc_to_canonical(acdc_gt)
    assert canonical.tolist() == [
        [[0, int(LabelId.RV_POOL), int(LabelId.MYOCARDIUM), int(LabelId.LV_POOL)]]
    ]
    roundtrip = remap_canonical_to_acdc(canonical)
    assert np.array_equal(roundtrip, acdc_gt)


def test_manifest_rejects_patient_split_leakage(tmp_path: Path) -> None:
    rec_a = PatientStudyRecord(
        patient_id="patient001",
        split="dev",
        group="DCM",
        ed_frame=1,
        es_frame=12,
        nb_frames=30,
        height_cm=180.0,
        weight_kg=80.0,
        ed_image_path=Path("a.nii.gz"),
        ed_gt_path=None,
        es_image_path=Path("b.nii.gz"),
        es_gt_path=None,
    )
    rec_b = PatientStudyRecord(
        patient_id="patient001",
        split="test",
        group="DCM",
        ed_frame=1,
        es_frame=12,
        nb_frames=30,
        height_cm=180.0,
        weight_kg=80.0,
        ed_image_path=Path("a.nii.gz"),
        ed_gt_path=None,
        es_image_path=Path("b.nii.gz"),
        es_gt_path=None,
    )
    with pytest.raises(ValueError, match="split leakage"):
        write_manifest_csv([rec_a, rec_b], tmp_path / "manifest.csv")

    valid_csv = write_manifest_csv([rec_a], tmp_path / "ok.csv")
    loaded = load_manifest_csv(valid_csv)
    assert len(loaded) == 1 and loaded[0].patient_id == "patient001"


def test_mnms_directory_guard_raises_clear_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="data-access agreement"):
        check_mnms_directory(tmp_path / "missing_mnms")


def test_fov_normalize_and_inverse_restores_native_geometry() -> None:
    img = np.random.default_rng(0).uniform(0, 100, size=(320, 384, 4)).astype(np.float32)
    scaled = scale_intensity_minmax(img)
    assert 0.0 <= float(scaled.min()) and float(scaled.max()) <= 1.0

    canvas, state = fov_normalize_volume(
        scaled, spacing_mm=(0.75, 0.75, 10.0), target_spacing_mm=1.5, canvas_size=256
    )
    assert canvas.shape == (256, 256, 4)

    fake_probs = np.zeros((4, 256, 256, 4), dtype=np.float32)
    fake_probs[0] = 0.7
    fake_probs[1, 100:150, 100:150, :] = 0.9
    restored = invert_probabilities_from_fov(fake_probs, state)
    assert restored.shape == (4, 320, 384, 4)
    assert np.allclose(restored.sum(axis=0), 1.0, atol=1e-4)
