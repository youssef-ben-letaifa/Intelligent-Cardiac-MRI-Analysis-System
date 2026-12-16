"""Inference pipelines: baseline MONAI SliceInferer and 4-view dihedral TTA."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Literal

import numpy as np
import torch
from monai.inferers import SliceInferer

from cardioquant.models.monai_bundle import LoadedBundle
from cardioquant.preprocessing.transforms import (
    fov_normalize_volume,
    invert_probabilities_from_fov,
    scale_intensity_minmax,
)
from cardioquant.types import InferenceOutput, LabelId, VolumeMetadata


def _run_slice_inferer_probs(
    volume_scaled: np.ndarray,
    network: torch.nn.Module,
    device: torch.device,
    roi_size: tuple[int, int] = (256, 256),
    spatial_dim: int = 2,
) -> np.ndarray:
    """Run 2D SliceInferer on a (H, W, S) float32 volume and return (4, H, W, S) probs."""
    tensor = torch.from_numpy(volume_scaled[None, None, ...]).to(device=device, dtype=torch.float32)
    inferer = SliceInferer(roi_size=roi_size, spatial_dim=spatial_dim)
    with torch.no_grad():
        logits = inferer(tensor, network)
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy().astype(np.float32)
    return probs


def _entropy_map(probs: np.ndarray) -> np.ndarray:
    """Normalized Shannon entropy in [0, 1] per voxel across 4 classes."""
    clipped = np.clip(probs, 1e-7, 1.0)
    raw_entropy = -np.sum(clipped * np.log(clipped), axis=0)
    return (raw_entropy / np.log(float(probs.shape[0]))).astype(np.float32)


def _dihedral_views() -> list[
    tuple[
        str,
        Callable[[np.ndarray], np.ndarray],
        Callable[[np.ndarray], np.ndarray],
    ]
]:
    """Four dihedral symmetries matching MONAI bundle RandAxisFlipd & RandRotate90d."""
    return [
        ("identity", lambda v: v, lambda p: p),
        (
            "flip_h",
            lambda v: np.flip(v, axis=0).copy(),
            lambda p: np.flip(p, axis=1).copy(),
        ),
        (
            "flip_v",
            lambda v: np.flip(v, axis=1).copy(),
            lambda p: np.flip(p, axis=2).copy(),
        ),
        (
            "rot90",
            lambda v: np.rot90(v, k=1, axes=(0, 1)).copy(),
            lambda p: np.rot90(p, k=-1, axes=(1, 2)).copy(),
        ),
    ]


def _dice_binary(a: np.ndarray, b: np.ndarray) -> float:
    denom = int(a.sum()) + int(b.sum())
    if denom == 0:
        return 1.0
    inter = int(np.logical_and(a, b).sum())
    return float(2.0 * inter / denom)


def predict_volume(
    image: np.ndarray,
    metadata: VolumeMetadata,
    bundle: LoadedBundle,
    patient_id: str,
    phase: Literal["ED", "ES"],
    mode: Literal["baseline", "tta4"] = "baseline",
    fov_normalize: bool = False,
    target_spacing_mm: float = 1.5,
    canvas_size: int = 256,
    roi_size: tuple[int, int] = (256, 256),
) -> InferenceOutput:
    """Run segmentation inference and compute spatial uncertainty maps."""
    t0 = time.perf_counter()

    scaled = scale_intensity_minmax(image)
    fov_state = None
    work_vol = scaled
    if fov_normalize:
        work_vol, fov_state = fov_normalize_volume(
            scaled,
            spacing_mm=metadata.spacing_mm,
            target_spacing_mm=target_spacing_mm,
            canvas_size=canvas_size,
        )

    if mode == "baseline":
        probs = _run_slice_inferer_probs(work_vol, bundle.network, bundle.device, roi_size=roi_size)
        if fov_state is not None:
            probs = invert_probabilities_from_fov(probs, fov_state)
        mask = np.argmax(probs, axis=0).astype(np.uint8)
        entropy = _entropy_map(probs)
        tta_disagreement = 0.0
        tta_struct_dice = {"lv_pool": 1.0, "myocardium": 1.0, "rv_pool": 1.0}
    elif mode == "tta4":
        view_probs: list[np.ndarray] = []
        for _, fwd, inv in _dihedral_views():
            aug_vol = fwd(work_vol)
            aug_probs = _run_slice_inferer_probs(
                aug_vol, bundle.network, bundle.device, roi_size=roi_size
            )
            native_work_probs = inv(aug_probs)
            if fov_state is not None:
                native_work_probs = invert_probabilities_from_fov(native_work_probs, fov_state)
            view_probs.append(native_work_probs)

        mean_probs = np.mean(np.stack(view_probs, axis=0), axis=0).astype(np.float32)
        mask = np.argmax(mean_probs, axis=0).astype(np.uint8)
        entropy = _entropy_map(mean_probs)

        struct_map = {
            "lv_pool": int(LabelId.LV_POOL),
            "myocardium": int(LabelId.MYOCARDIUM),
            "rv_pool": int(LabelId.RV_POOL),
        }
        tta_struct_dice = {}
        for name, cid in struct_map.items():
            ref = mask == cid
            dices = [_dice_binary(np.argmax(vp, axis=0) == cid, ref) for vp in view_probs]
            tta_struct_dice[name] = float(np.mean(dices))

        tta_disagreement = float(1.0 - np.mean(list(tta_struct_dice.values())))
        probs = mean_probs
    else:
        raise ValueError(f"Unsupported inference mode: {mode}")

    runtime = time.perf_counter() - t0
    return InferenceOutput(
        patient_id=patient_id,
        phase=phase,
        mask=mask,
        probabilities=probs,
        entropy_map=entropy,
        tta_disagreement=tta_disagreement,
        tta_structure_dice=tta_struct_dice,
        mode=mode,
        metadata=metadata,
        runtime_sec=runtime,
    )
