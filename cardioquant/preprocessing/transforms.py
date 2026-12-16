"""Preprocessing transforms matching MONAI bundle and reversible 2D FOV scaling."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import zoom


def scale_intensity_minmax(image: np.ndarray) -> np.ndarray:
    """Scale intensity to [0, 1] matching MONAI ScaleIntensityd."""
    arr = np.asarray(image, dtype=np.float32)
    vmin = float(arr.min())
    vmax = float(arr.max())
    denom = vmax - vmin
    if denom <= 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - vmin) / denom).astype(np.float32)


@dataclass(frozen=True)
class FOVTransformState:
    """Reversible in-plane spacing and canvas pad/crop metadata (preserves Z slices)."""

    orig_shape: tuple[int, int, int]
    resampled_hw: tuple[int, int]
    canvas_size: int
    orig_spacing_xy: tuple[float, float]
    target_spacing_mm: float


def _center_pad_or_crop_2d(slice_2d: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Center-crop or zero-pad a 2D array to (target_h, target_w)."""
    h, w = slice_2d.shape
    out = np.zeros((target_h, target_w), dtype=slice_2d.dtype)

    src_y0 = max(0, (h - target_h) // 2)
    src_x0 = max(0, (w - target_w) // 2)
    dst_y0 = max(0, (target_h - h) // 2)
    dst_x0 = max(0, (target_w - w) // 2)

    copy_h = min(h, target_h)
    copy_w = min(w, target_w)

    out[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = slice_2d[
        src_y0 : src_y0 + copy_h, src_x0 : src_x0 + copy_w
    ]
    return out


def fov_normalize_volume(
    image: np.ndarray,
    spacing_mm: tuple[float, float, float],
    target_spacing_mm: float = 1.5,
    canvas_size: int = 256,
) -> tuple[np.ndarray, FOVTransformState]:
    """Resample 2D slices in-plane toward target spacing and fit to square canvas.

    Through-plane slice spacing (Z) is untouched because short-axis cardiac stacks
    are anisotropic (5-10 mm) and the upstream model operates per 2D slice.
    """
    h, w, s = image.shape
    dx, dy, _ = spacing_mm
    scale_x = dx / target_spacing_mm
    scale_y = dy / target_spacing_mm

    res_h = max(1, int(round(h * scale_x)))
    res_w = max(1, int(round(w * scale_y)))

    out = np.zeros((canvas_size, canvas_size, s), dtype=np.float32)
    for k in range(s):
        resampled = zoom(
            image[:, :, k].astype(np.float32),
            zoom=(res_h / h, res_w / w),
            order=1,
            mode="constant",
            cval=0.0,
        )
        out[:, :, k] = _center_pad_or_crop_2d(resampled, canvas_size, canvas_size)

    state = FOVTransformState(
        orig_shape=(h, w, s),
        resampled_hw=(res_h, res_w),
        canvas_size=canvas_size,
        orig_spacing_xy=(dx, dy),
        target_spacing_mm=target_spacing_mm,
    )
    return out, state


def invert_probabilities_from_fov(
    probs_canvas: np.ndarray,
    state: FOVTransformState,
) -> np.ndarray:
    """Restore (C, canvas, canvas, S) softmax probabilities to native (C, H, W, S).

    Continuous probability maps are inverted prior to argmax discretization so
    discrete labels are never interpolated with continuous splines.
    """
    c_num, _, _, s = probs_canvas.shape
    orig_h, orig_w, _ = state.orig_shape
    res_h, res_w = state.resampled_hw

    restored = np.zeros((c_num, orig_h, orig_w, s), dtype=np.float32)
    for c in range(c_num):
        for k in range(s):
            unpadded = _center_pad_or_crop_2d(probs_canvas[c, :, :, k], res_h, res_w)
            restored[c, :, :, k] = zoom(
                unpadded,
                zoom=(orig_h / res_h, orig_w / res_w),
                order=1,
                mode="constant",
                cval=1.0 if c == 0 else 0.0,
            )

    # Re-normalize simplex probabilities after bilinear restoration
    prob_sum = np.clip(restored.sum(axis=0, keepdims=True), 1e-8, None)
    return (restored / prob_sum).astype(np.float32)
