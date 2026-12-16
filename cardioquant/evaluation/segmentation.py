"""3D anisotropic physical-space segmentation metrics (Dice, HD95, ASSD, Surface Dice)."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

from cardioquant.types import CANONICAL_LABELS, FOREGROUND_LABELS


def _surface_voxels(mask: np.ndarray) -> np.ndarray:
    """Extract 6-connected boundary surface voxels of a 3D binary mask."""
    if not np.any(mask):
        return mask
    eroded = binary_erosion(mask, border_value=0)
    return np.logical_and(mask, ~eroded)


def _surface_distances(
    a_surf: np.ndarray,
    b_surf: np.ndarray,
    spacing_mm: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute physical surface-to-surface Euclidean distances (a->b and b->a) in mm."""
    dt_b = distance_transform_edt(~b_surf, sampling=spacing_mm)
    dt_a = distance_transform_edt(~a_surf, sampling=spacing_mm)
    d_ab = dt_b[a_surf]
    d_ba = dt_a[b_surf]
    return d_ab, d_ba


def compute_volume_segmentation_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    spacing_mm: tuple[float, float, float],
    surface_tolerance_mm: float = 2.0,
) -> list[dict[str, float | int | str | bool]]:
    """Compute per-structure Dice, HD95, ASSD, Surface Dice, and empty-mask flags."""
    if pred.shape != gt.shape:
        raise ValueError(f"Prediction shape {pred.shape} != ground truth {gt.shape}")

    rows: list[dict[str, float | int | str | bool]] = []
    for cid in FOREGROUND_LABELS:
        name = CANONICAL_LABELS[int(cid)]
        p_bin = pred == int(cid)
        g_bin = gt == int(cid)

        p_vox = int(np.sum(p_bin))
        g_vox = int(np.sum(g_bin))
        empty_pred = p_vox == 0
        empty_gt = g_vox == 0

        if empty_pred and empty_gt:
            dice = 1.0
            hd95 = 0.0
            assd = 0.0
            sdice = 1.0
        elif empty_pred or empty_gt:
            dice = 0.0
            hd95 = float("nan")
            assd = float("nan")
            sdice = 0.0
        else:
            inter = int(np.sum(np.logical_and(p_bin, g_bin)))
            dice = float(2.0 * inter / (p_vox + g_vox))
            p_surf = _surface_voxels(p_bin)
            g_surf = _surface_voxels(g_bin)
            d_pg, d_gp = _surface_distances(p_surf, g_surf, spacing_mm)
            all_d = np.concatenate([d_pg, d_gp])
            hd95 = float(np.percentile(all_d, 95))
            assd = float(0.5 * (np.mean(d_pg) + np.mean(d_gp)))
            tol_p = int(np.sum(d_pg <= surface_tolerance_mm))
            tol_g = int(np.sum(d_gp <= surface_tolerance_mm))
            sdice = float((tol_p + tol_g) / (len(d_pg) + len(d_gp)))

        rows.append(
            {
                "structure": name,
                "label_id": int(cid),
                "pred_voxels": p_vox,
                "gt_voxels": g_vox,
                "empty_pred": empty_pred,
                "empty_gt": empty_gt,
                "dice": dice,
                "hd95_mm": hd95,
                "assd_mm": assd,
                "surface_dice_2mm": sdice,
            }
        )
    return rows
