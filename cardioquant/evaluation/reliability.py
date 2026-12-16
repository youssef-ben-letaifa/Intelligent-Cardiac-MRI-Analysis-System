"""QC failure discrimination, uncertainty association, and selective risk-coverage."""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from cardioquant.evaluation.clinical import compute_agreement_stats


def evaluate_qc_methods(
    y_fail: np.ndarray,
    ef_abs_err: np.ndarray,
    min_dice: np.ndarray,
    score_map: dict[str, np.ndarray],
) -> list[dict[str, float | str]]:
    """Compare QC risk scores on failure detection (AUROC/AUPRC) and error rank correlation."""
    y = np.asarray(y_fail, dtype=np.int32)
    rows: list[dict[str, float | str]] = []
    has_both = len(np.unique(y)) >= 2

    for method, raw_scores in score_map.items():
        s = np.asarray(raw_scores, dtype=np.float64)
        auroc = float(roc_auc_score(y, s)) if has_both else float("nan")
        auprc = float(average_precision_score(y, s)) if has_both else float("nan")
        rho_ef = float(spearmanr(s, ef_abs_err).statistic) if np.std(s) > 0 else float("nan")
        rho_dice = float(spearmanr(s, 1.0 - min_dice).statistic) if np.std(s) > 0 else float("nan")
        rows.append(
            {
                "method": method,
                "n": float(len(y)),
                "fail_rate": float(np.mean(y)),
                "auroc": auroc,
                "auprc": auprc,
                "spearman_vs_ef_abs_err": rho_ef,
                "spearman_vs_min_dice_loss": rho_dice,
            }
        )
    return rows


def compute_risk_coverage_curve(
    pred_ef: np.ndarray,
    gt_ef: np.ndarray,
    min_dice: np.ndarray,
    score_map: dict[str, np.ndarray],
    coverages: tuple[float, ...] = (1.0, 0.9, 0.8, 0.7, 0.6),
) -> list[dict[str, float | str]]:
    """Evaluate accepted-set EF MAE, Bland-Altman LoA width, and min Dice across coverages."""
    rows: list[dict[str, float | str]] = []
    n_total = len(pred_ef)
    for method, raw_scores in score_map.items():
        s = np.asarray(raw_scores, dtype=np.float64)
        order = np.argsort(s)  # ascending risk -> keep lowest-risk studies
        for cov in coverages:
            k = max(2, int(round(cov * n_total)))
            keep = order[:k]
            stats = compute_agreement_stats(pred_ef[keep], gt_ef[keep])
            rows.append(
                {
                    "method": method,
                    "coverage": float(k / n_total),
                    "n_accepted": float(k),
                    "lv_ef_mae": stats["mae"],
                    "lv_ef_rmse": stats["rmse"],
                    "lv_ef_bias": stats["bias"],
                    "lv_ef_loa_width": stats["loa_width"],
                    "mean_min_dice": float(np.mean(min_dice[keep])),
                }
            )
    return rows
