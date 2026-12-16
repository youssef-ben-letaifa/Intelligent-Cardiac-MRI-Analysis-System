"""Shared synthetic cardiac MRI phantom fixtures for deterministic unit tests."""

from __future__ import annotations

import numpy as np
import pytest

from cardioquant.types import InferenceOutput, LabelId, VolumeMetadata


def make_concentric_cardiac_mask(
    shape: tuple[int, int, int] = (64, 64, 6),
    lv_r: float = 10.0,
    myo_outer_r: float = 15.0,
    rv_offset_x: float = 17.0,
    rv_r: float = 8.0,
    active_slices: tuple[int, ...] = (1, 2, 3, 4),
) -> np.ndarray:
    """Create a 3D concentric LV + myocardium + lateral RV binary label mask."""
    h, w, s = shape
    yy, xx = np.ogrid[:h, :w]
    cy, cx = h / 2.0, w / 2.0
    mask = np.zeros(shape, dtype=np.uint8)
    d_lv = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    d_rv = np.sqrt((yy - cy) ** 2 + (xx - (cx + rv_offset_x)) ** 2)

    lv = d_lv <= lv_r
    myo = (d_lv > lv_r) & (d_lv <= myo_outer_r)
    rv = (d_rv <= rv_r) & (d_lv > myo_outer_r)

    for z in active_slices:
        sl = mask[:, :, z]
        sl[lv] = int(LabelId.LV_POOL)
        sl[myo] = int(LabelId.MYOCARDIUM)
        sl[rv] = int(LabelId.RV_POOL)
        mask[:, :, z] = sl
    return mask


def mask_to_inference_output(
    mask: np.ndarray,
    patient_id: str,
    phase: str,
    spacing_mm: tuple[float, float, float] = (1.5, 1.5, 10.0),
    confidence: float = 0.96,
    tta_dice: float = 0.95,
) -> InferenceOutput:
    """Construct a deterministic InferenceOutput from a canonical integer mask."""
    h, w, s = mask.shape
    probs = np.full((4, h, w, s), (1.0 - confidence) / 3.0, dtype=np.float32)
    for c in range(4):
        probs[c, mask == c] = confidence
    clipped = np.clip(probs, 1e-7, 1.0)
    ent = (-np.sum(clipped * np.log(clipped), axis=0) / np.log(4.0)).astype(np.float32)
    meta = VolumeMetadata(
        spacing_mm=spacing_mm,
        affine=np.diag([-spacing_mm[0], -spacing_mm[1], spacing_mm[2], 1.0]),
        axis_codes=("L", "P", "S"),
        shape=shape_tuple(mask),
    )
    return InferenceOutput(
        patient_id=patient_id,
        phase=phase,  # type: ignore[arg-type]
        mask=mask,
        probabilities=probs,
        entropy_map=ent,
        tta_disagreement=1.0 - tta_dice,
        tta_structure_dice={"lv_pool": tta_dice, "myocardium": tta_dice, "rv_pool": tta_dice},
        mode="tta4",
        metadata=meta,
    )


def shape_tuple(arr: np.ndarray) -> tuple[int, int, int]:
    return (int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2]))


@pytest.fixture
def clean_ed_es_pair() -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Return clean ED/ES concentric masks with conserved myocardial voxel count."""
    ed = make_concentric_cardiac_mask(lv_r=11.0, myo_outer_r=15.0, rv_r=9.0)
    # At ES, LV shrinks (lv_r=7.0); match outer radius so myocardial ring area is conserved
    es = make_concentric_cardiac_mask(lv_r=7.0, myo_outer_r=12.37, rv_offset_x=15.0, rv_r=6.5)
    return ed, es, (1.5, 1.5, 10.0)
