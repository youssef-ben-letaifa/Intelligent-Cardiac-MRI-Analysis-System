"""Tests for physical-space segmentation, Bland-Altman, and QC reliability metrics."""

from __future__ import annotations

import numpy as np

from cardioquant.evaluation import (
    bootstrap_metric_ci,
    compute_agreement_stats,
    compute_risk_coverage_curve,
    compute_volume_segmentation_metrics,
    evaluate_qc_methods,
)
from tests.conftest import make_concentric_cardiac_mask


def test_segmentation_metrics_perfect_and_empty_pred() -> None:
    gt = make_concentric_cardiac_mask()
    spacing = (1.5, 1.5, 10.0)
    perfect = compute_volume_segmentation_metrics(gt, gt, spacing_mm=spacing)
    assert all(
        r["dice"] == 1.0 and r["hd95_mm"] == 0.0 and r["surface_dice_2mm"] == 1.0 for r in perfect
    )

    empty = np.zeros_like(gt)
    failed = compute_volume_segmentation_metrics(empty, gt, spacing_mm=spacing)
    assert all(
        r["dice"] == 0.0 and r["empty_pred"] is True and np.isnan(float(r["hd95_mm"]))
        for r in failed
    )


def test_clinical_agreement_and_bootstrap_ci() -> None:
    gt = np.array([50.0, 55.0, 60.0, 65.0, 70.0])
    pred = gt + 2.0  # constant +2.0 bias
    stats = compute_agreement_stats(pred, gt)
    assert np.isclose(stats["bias"], 2.0)
    assert np.isclose(stats["mae"], 2.0)
    assert np.isclose(stats["loa_width"], 0.0)

    pt, lo, hi = bootstrap_metric_ci(np.abs(pred - gt), n_boot=200, seed=42)
    assert lo <= pt <= hi


def test_qc_discrimination_and_risk_coverage() -> None:
    y_fail = np.array([0, 0, 0, 1, 1, 1])
    ef_err = np.array([1.0, 1.5, 2.0, 8.0, 10.0, 12.0])
    min_dice = np.array([0.92, 0.90, 0.88, 0.65, 0.60, 0.50])
    good_scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9, 0.95])
    rand_scores = np.array([0.5, 0.4, 0.6, 0.45, 0.55, 0.5])

    res = evaluate_qc_methods(
        y_fail, ef_err, min_dice, {"ma_qc": good_scores, "baseline": rand_scores}
    )
    by_m = {r["method"]: r for r in res}
    assert by_m["ma_qc"]["auroc"] == 1.0

    rc = compute_risk_coverage_curve(
        pred_ef=50.0 + ef_err,
        gt_ef=np.full(6, 50.0),
        min_dice=min_dice,
        score_map={"ma_qc": good_scores},
        coverages=(1.0, 0.5),
    )
    half = [r for r in rc if r["coverage"] == 0.5][0]
    assert half["lv_ef_mae"] < 2.0
