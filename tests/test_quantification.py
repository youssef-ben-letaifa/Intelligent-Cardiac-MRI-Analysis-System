"""Tests for physical cardiac MRI quantification."""

from __future__ import annotations

import numpy as np

from cardioquant.quantification import compute_phase_measurements, compute_study_measurements
from cardioquant.types import LabelId


def test_exact_voxel_to_ml_and_mass_conversion() -> None:
    mask = np.zeros((32, 32, 5), dtype=np.uint8)
    # 100 voxels of LV, 200 voxels of MYO, 50 voxels of RV across slices
    mask[5:15, 5:15, 1] = int(LabelId.LV_POOL)
    mask[15:25, 5:25, 2] = int(LabelId.MYOCARDIUM)
    mask[5:10, 20:30, 3] = int(LabelId.RV_POOL)

    spacing = (2.0, 2.0, 10.0)  # 40 mm^3 = 0.04 mL per voxel
    q = compute_phase_measurements(
        mask, spacing, patient_id="p_test", phase="ED", myo_density_g_per_ml=1.05
    )

    assert np.isclose(q.lv_volume_ml, 100 * 0.04)
    assert np.isclose(q.myo_volume_ml, 200 * 0.04)
    assert np.isclose(q.rv_volume_ml, 50 * 0.04)
    assert np.isclose(q.myo_mass_g, 200 * 0.04 * 1.05)
    assert q.lv_active_slices == 1
    assert q.myo_active_slices == 1
    assert q.rv_active_slices == 1


def test_study_ejection_fraction_and_mass_conservation(
    clean_ed_es_pair: tuple[np.ndarray, np.ndarray, tuple[float, float, float]],
) -> None:
    ed, es, spacing = clean_ed_es_pair
    study = compute_study_measurements(ed, es, spacing, spacing, patient_id="syn01")
    expected_ef = ((study.ed.lv_volume_ml - study.es.lv_volume_ml) / study.ed.lv_volume_ml) * 100.0
    assert np.isclose(study.lv_ef_pct, expected_ef)
    assert 40.0 < study.lv_ef_pct < 75.0
    assert study.myo_mass_rel_diff < 0.05


def test_zero_edv_returns_zero_ef_without_division_error() -> None:
    empty = np.zeros((16, 16, 3), dtype=np.uint8)
    study = compute_study_measurements(
        empty, empty, (1.5, 1.5, 10.0), (1.5, 1.5, 10.0), patient_id="empty"
    )
    assert study.lv_ef_pct == 0.0
    assert study.rv_ef_pct == 0.0
    assert study.myo_mass_rel_diff == 1.0
