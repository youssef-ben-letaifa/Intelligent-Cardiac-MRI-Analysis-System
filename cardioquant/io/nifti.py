"""NIfTI volume I/O and spatial geometry verification."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np

from cardioquant.types import VolumeMetadata


def load_nifti_volume(path: Path) -> tuple[np.ndarray, VolumeMetadata]:
    """Load a 3D NIfTI volume, preserving affine, spacing, and axis orientation."""
    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"NIfTI file not found: {resolved}")

    img = nib.load(str(resolved))
    data = np.asarray(img.get_fdata(dtype=np.float32), dtype=np.float32)
    if data.ndim != 3:
        raise ValueError(
            f"Expected a 3D short-axis NIfTI stack at {resolved}, got shape {data.shape}."
        )
    if not np.all(np.isfinite(data)):
        raise ValueError(f"Non-finite voxel values detected in NIfTI file: {resolved}")

    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    if any(z <= 0.0 for z in zooms):
        raise ValueError(f"Non-positive voxel spacing {zooms} in {resolved}")

    affine = np.asarray(img.affine, dtype=np.float64)
    axcodes = tuple(str(c) for c in nib.aff2axcodes(affine))
    meta = VolumeMetadata(
        spacing_mm=zooms,
        affine=affine,
        axis_codes=axcodes,  # type: ignore[arg-type]
        shape=(int(data.shape[0]), int(data.shape[1]), int(data.shape[2])),
        source_path=resolved,
    )
    return data, meta


def check_alignment(
    image_meta: VolumeMetadata,
    mask_meta: VolumeMetadata,
    atol: float = 1e-3,
) -> None:
    """Verify that image and mask share identical shape, spacing, and affine."""
    if image_meta.shape != mask_meta.shape:
        raise ValueError(
            f"Shape mismatch between image {image_meta.shape} and mask {mask_meta.shape}."
        )
    if not np.allclose(image_meta.spacing_mm, mask_meta.spacing_mm, atol=atol):
        raise ValueError(
            f"Spacing mismatch: image {image_meta.spacing_mm} vs mask {mask_meta.spacing_mm}."
        )
    if not np.allclose(image_meta.affine, mask_meta.affine, atol=atol):
        raise ValueError("Affine mismatch between image and mask.")


def save_nifti_mask(
    mask: np.ndarray,
    metadata: VolumeMetadata,
    output_path: Path,
) -> Path:
    """Save a 3D integer segmentation mask with original affine and spacing."""
    if mask.ndim != 3:
        raise ValueError(f"Expected 3D mask, got shape {mask.shape}.")
    if tuple(int(x) for x in mask.shape) != metadata.shape:
        raise ValueError(
            f"Mask shape {mask.shape} does not match reference metadata shape {metadata.shape}."
        )

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    nifti_img = nib.Nifti1Image(mask.astype(np.uint8), affine=metadata.affine)
    nifti_img.header.set_zooms(metadata.spacing_mm)
    nib.save(nifti_img, str(target))
    return target
