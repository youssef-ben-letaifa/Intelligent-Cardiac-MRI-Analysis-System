"""Pure physical quantification of ventricular volumes, EF, and myocardial mass."""

from __future__ import annotations

from typing import Literal

import numpy as np

from cardioquant.types import LabelId, PhaseQuantification, StudyQuantification

DEFAULT_MYOCARDIAL_DENSITY_G_PER_ML = 1.05


def _voxel_volume_ml(spacing_mm: tuple[float, float, float]) -> float:
    """Convert (dx, dy, dz) in millimeters to voxel volume in milliliters (cm^3)."""
    dx, dy, dz = spacing_mm
    if dx <= 0.0 or dy <= 0.0 or dz <= 0.0:
        raise ValueError(f"Spacing values must be positive, got {spacing_mm}")
    return float(dx * dy * dz / 1000.0)


def _active_slice_count(mask: np.ndarray, label_id: int) -> int:
    """Count short-axis slices containing at least one voxel of label_id."""
    present_per_slice = np.any(mask == label_id, axis=(0, 1))
    return int(np.sum(present_per_slice))


def compute_phase_measurements(
    mask: np.ndarray,
    spacing_mm: tuple[float, float, float],
    patient_id: str,
    phase: Literal["ED", "ES"],
    myo_density_g_per_ml: float = DEFAULT_MYOCARDIAL_DENSITY_G_PER_ML,
) -> PhaseQuantification:
    """Compute physical LV/RV blood pool volumes and myocardial mass via Simpson's rule.

    Integration sums per-slice segmented pixel areas multiplied by voxel in-plane
    area (dx * dy) and slice thickness/spacing (dz). Basal and apical boundary slices
    are included whenever segmented without partial-slice truncation.
    """
    if mask.ndim != 3:
        raise ValueError(f"Expected 3D mask (H, W, S), got shape {mask.shape}")
    if myo_density_g_per_ml <= 0.0:
        raise ValueError(f"Myocardial density must be positive, got {myo_density_g_per_ml}")

    vox_ml = _voxel_volume_ml(spacing_mm)
    lv_vox = int(np.sum(mask == int(LabelId.LV_POOL)))
    myo_vox = int(np.sum(mask == int(LabelId.MYOCARDIUM)))
    rv_vox = int(np.sum(mask == int(LabelId.RV_POOL)))

    myo_vol_ml = float(myo_vox * vox_ml)
    return PhaseQuantification(
        patient_id=patient_id,
        phase=phase,
        lv_volume_ml=float(lv_vox * vox_ml),
        rv_volume_ml=float(rv_vox * vox_ml),
        myo_volume_ml=myo_vol_ml,
        myo_mass_g=float(myo_vol_ml * myo_density_g_per_ml),
        myo_density_g_per_ml=float(myo_density_g_per_ml),
        num_slices=int(mask.shape[2]),
        lv_active_slices=_active_slice_count(mask, int(LabelId.LV_POOL)),
        rv_active_slices=_active_slice_count(mask, int(LabelId.RV_POOL)),
        myo_active_slices=_active_slice_count(mask, int(LabelId.MYOCARDIUM)),
        slice_thickness_mm=float(spacing_mm[2]),
        in_plane_spacing_mm=(float(spacing_mm[0]), float(spacing_mm[1])),
    )


def _ejection_fraction_pct(edv: float, esv: float) -> float:
    if edv <= 1e-6:
        return 0.0
    return float(((edv - esv) / edv) * 100.0)


def compute_study_measurements(
    ed_mask: np.ndarray,
    es_mask: np.ndarray,
    ed_spacing_mm: tuple[float, float, float],
    es_spacing_mm: tuple[float, float, float],
    patient_id: str,
    group: str = "UNKNOWN",
    split: str = "custom",
    myo_density_g_per_ml: float = DEFAULT_MYOCARDIAL_DENSITY_G_PER_ML,
) -> StudyQuantification:
    """Compute paired ED/ES ventricular volumes, stroke volumes, EF, and mass delta."""
    ed_q = compute_phase_measurements(
        ed_mask,
        ed_spacing_mm,
        patient_id=patient_id,
        phase="ED",
        myo_density_g_per_ml=myo_density_g_per_ml,
    )
    es_q = compute_phase_measurements(
        es_mask,
        es_spacing_mm,
        patient_id=patient_id,
        phase="ES",
        myo_density_g_per_ml=myo_density_g_per_ml,
    )

    lv_sv = float(ed_q.lv_volume_ml - es_q.lv_volume_ml)
    rv_sv = float(ed_q.rv_volume_ml - es_q.rv_volume_ml)
    lv_ef = _ejection_fraction_pct(ed_q.lv_volume_ml, es_q.lv_volume_ml)
    rv_ef = _ejection_fraction_pct(ed_q.rv_volume_ml, es_q.rv_volume_ml)

    mass_mean = float(0.5 * (ed_q.myo_mass_g + es_q.myo_mass_g))
    mass_rel_diff = (
        float(abs(ed_q.myo_mass_g - es_q.myo_mass_g) / mass_mean) if mass_mean > 1e-6 else 1.0
    )

    return StudyQuantification(
        patient_id=patient_id,
        group=group,
        split=split,
        ed=ed_q,
        es=es_q,
        lv_sv_ml=lv_sv,
        lv_ef_pct=lv_ef,
        rv_sv_ml=rv_sv,
        rv_ef_pct=rv_ef,
        myo_mass_mean_g=mass_mean,
        myo_mass_rel_diff=mass_rel_diff,
    )
