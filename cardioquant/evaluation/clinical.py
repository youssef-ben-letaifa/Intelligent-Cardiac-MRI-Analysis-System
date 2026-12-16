"""Clinical measurement agreement (MAE, RMSE, Bland-Altman LoA, bootstrap CIs)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.stats import pearsonr, spearmanr


def compute_agreement_stats(
    pred: np.ndarray,
    gt: np.ndarray,
) -> dict[str, float]:
    """Compute MAE, RMSE, bias (pred - gt), Bland-Altman 95% LoA, and correlations."""
    p = np.asarray(pred, dtype=np.float64)
    g = np.asarray(gt, dtype=np.float64)
    mask = np.isfinite(p) & np.isfinite(g)
    p = p[mask]
    g = g[mask]
    if len(p) == 0:
        return {
            "n": 0.0,
            "mae": float("nan"),
            "rmse": float("nan"),
            "bias": float("nan"),
            "sd_diff": float("nan"),
            "loa_lower": float("nan"),
            "loa_upper": float("nan"),
            "loa_width": float("nan"),
            "pearson_r": float("nan"),
            "spearman_r": float("nan"),
        }

    diff = p - g
    bias = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    loa_lower = float(bias - 1.96 * sd_diff)
    loa_upper = float(bias + 1.96 * sd_diff)

    pr = (
        float(pearsonr(p, g).statistic)
        if len(p) > 2 and np.std(p) > 0 and np.std(g) > 0
        else float("nan")
    )
    sr = (
        float(spearmanr(p, g).statistic)
        if len(p) > 2 and np.std(p) > 0 and np.std(g) > 0
        else float("nan")
    )

    return {
        "n": float(len(p)),
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "bias": bias,
        "sd_diff": sd_diff,
        "loa_lower": loa_lower,
        "loa_upper": loa_upper,
        "loa_width": float(loa_upper - loa_lower),
        "pearson_r": pr,
        "spearman_r": sr,
    }


def bootstrap_metric_ci(
    values: np.ndarray,
    stat_fn: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Compute point estimate and patient-level bootstrap percentile CI."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    point = float(stat_fn(arr))
    if len(arr) == 1:
        return point, point, point

    rng = np.random.default_rng(seed)
    n = len(arr)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[b] = stat_fn(arr[idx])

    lo = float(np.percentile(boots, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boots, 100.0 * (1.0 - alpha / 2.0)))
    return point, lo, hi
