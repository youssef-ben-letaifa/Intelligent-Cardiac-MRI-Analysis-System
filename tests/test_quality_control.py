"""Tests for Measurement-Aware Quality Control (MA-QC) invariants and calibrator."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cardioquant.quality_control import CalibratedMAQCModel, extract_qc_features, score_study_qc
from cardioquant.quantification import compute_study_measurements
from cardioquant.types import LabelId
from tests.conftest import make_concentric_cardiac_mask, mask_to_inference_output


def test_clean_study_passes_ma_qc(
    clean_ed_es_pair: tuple[np.ndarray, np.ndarray, tuple[float, float, float]],
) -> None:
    ed, es, spacing = clean_ed_es_pair
    ed_out = mask_to_inference_output(ed, "clean01", "ED", spacing_mm=spacing)
    es_out = mask_to_inference_output(es, "clean01", "ES", spacing_mm=spacing)
    quant = compute_study_measurements(ed, es, spacing, spacing, patient_id="clean01")
    report = score_study_qc(ed_out, es_out, quant)

    assert report.status == "PASS"
    assert report.features["internal_slice_gaps"] == 0.0
    assert report.features["min_lv_myo_contact"] > 0.85
    assert report.ma_qc_risk_score < 0.40


def test_ma_qc_rejects_seeded_failure_modes(
    clean_ed_es_pair: tuple[np.ndarray, np.ndarray, tuple[float, float, float]],
) -> None:
    ed, es, spacing = clean_ed_es_pair

    # 1. Slice dropout in ES LV
    es_gap = es.copy()
    es_gap[:, :, 2] = 0
    q_gap = compute_study_measurements(ed, es_gap, spacing, spacing, patient_id="gap")
    rep_gap = score_study_qc(
        mask_to_inference_output(ed, "gap", "ED", spacing),
        mask_to_inference_output(es_gap, "gap", "ES", spacing),
        q_gap,
    )
    assert rep_gap.features["internal_slice_gaps"] >= 1.0
    assert rep_gap.status == "REJECT"

    # 2. ED-ES myocardial mass conservation break (double ES myocardium)
    es_mass_err = make_concentric_cardiac_mask(
        lv_r=7.0, myo_outer_r=17.5, rv_offset_x=20.0, rv_r=6.5
    )
    q_mass = compute_study_measurements(ed, es_mass_err, spacing, spacing, patient_id="mass")
    rep_mass = score_study_qc(
        mask_to_inference_output(ed, "mass", "ED", spacing),
        mask_to_inference_output(es_mass_err, "mass", "ES", spacing),
        q_mass,
    )
    assert rep_mass.features["myo_mass_rel_diff"] > 0.30
    assert rep_mass.status == "REJECT"

    # 3. LV/RV swap breaks LV-myocardium containment
    es_swapped = es.copy()
    lv_vox = es_swapped == int(LabelId.LV_POOL)
    rv_vox = es_swapped == int(LabelId.RV_POOL)
    es_swapped[lv_vox] = int(LabelId.RV_POOL)
    es_swapped[rv_vox] = int(LabelId.LV_POOL)
    q_swap = compute_study_measurements(ed, es_swapped, spacing, spacing, patient_id="swap")
    rep_swap = score_study_qc(
        mask_to_inference_output(ed, "swap", "ED", spacing),
        mask_to_inference_output(es_swapped, "swap", "ES", spacing),
        q_swap,
    )
    assert rep_swap.features["min_lv_myo_contact"] < 0.40
    assert rep_swap.status == "REJECT"


def test_calibrated_ma_qc_model_fit_and_json_roundtrip(
    tmp_path: Path,
    clean_ed_es_pair: tuple[np.ndarray, np.ndarray, tuple[float, float, float]],
) -> None:
    ed, es, spacing = clean_ed_es_pair
    feats = []
    labels = []
    for i in range(6):
        good_ed = mask_to_inference_output(ed, f"g{i}", "ED", spacing, tta_dice=0.96)
        good_es = mask_to_inference_output(es, f"g{i}", "ES", spacing, tta_dice=0.95)
        q_good = compute_study_measurements(ed, es, spacing, spacing, f"g{i}")
        feats.append(extract_qc_features(good_ed, good_es, q_good))
        labels.append(0)

        bad_es_mask = es.copy()
        bad_es_mask[:, :, 2] = 0
        bad_es = mask_to_inference_output(bad_es_mask, f"b{i}", "ES", spacing, tta_dice=0.60)
        q_bad = compute_study_measurements(ed, bad_es_mask, spacing, spacing, f"b{i}")
        feats.append(extract_qc_features(good_ed, bad_es, q_bad))
        labels.append(1)

    model = CalibratedMAQCModel.fit(feats, labels)
    saved = model.to_json(tmp_path / "ma_qc.json")
    reloaded = CalibratedMAQCModel.from_json(saved)
    assert reloaded.predict_risk(feats[1]) > reloaded.predict_risk(feats[0])
