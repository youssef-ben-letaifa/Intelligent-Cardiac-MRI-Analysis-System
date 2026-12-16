"""Core domain types and canonical label contracts for CardioQuant."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field


class LabelId(IntEnum):
    """Canonical segmentation class IDs matching MONAI ventricular_short_axis_3label."""

    BACKGROUND = 0
    LV_POOL = 1
    MYOCARDIUM = 2
    RV_POOL = 3


CANONICAL_LABELS: dict[int, str] = {
    LabelId.BACKGROUND: "background",
    LabelId.LV_POOL: "lv_pool",
    LabelId.MYOCARDIUM: "myocardium",
    LabelId.RV_POOL: "rv_pool",
}

FOREGROUND_LABELS: tuple[LabelId, ...] = (
    LabelId.LV_POOL,
    LabelId.MYOCARDIUM,
    LabelId.RV_POOL,
)

QualityStatus = Literal["PASS", "REVIEW", "REJECT"]


@dataclass(frozen=True)
class VolumeMetadata:
    """Spatial geometry and source provenance for a 3D cardiac MRI volume."""

    spacing_mm: tuple[float, float, float]
    affine: np.ndarray
    axis_codes: tuple[str, str, str]
    shape: tuple[int, int, int]
    source_path: Path | None = None


@dataclass
class CardiacVolume:
    """In-memory 3D short-axis MRI volume and optional canonical ground-truth mask."""

    patient_id: str
    phase: Literal["ED", "ES"]
    frame_index: int
    image: np.ndarray
    metadata: VolumeMetadata
    ground_truth: np.ndarray | None = None
    group: str = "UNKNOWN"
    split: Literal["dev", "test", "custom"] = "custom"


@dataclass(frozen=True)
class PatientStudyRecord:
    """Manifest entry representing a single patient's ED/ES study."""

    patient_id: str
    split: Literal["dev", "test"]
    group: str
    ed_frame: int
    es_frame: int
    nb_frames: int
    height_cm: float | None
    weight_kg: float | None
    ed_image_path: Path
    ed_gt_path: Path | None
    es_image_path: Path
    es_gt_path: Path | None


@dataclass
class InferenceOutput:
    """Predicted canonical mask, calibrated probabilities, and uncertainty maps."""

    patient_id: str
    phase: Literal["ED", "ES"]
    mask: np.ndarray
    probabilities: np.ndarray  # shape: (4, H, W, S), float32
    entropy_map: np.ndarray  # shape: (H, W, S), float32
    tta_disagreement: float
    tta_structure_dice: dict[str, float]
    mode: str
    metadata: VolumeMetadata
    runtime_sec: float = 0.0


class PhaseQuantification(BaseModel):
    """Volumetric measurements for a single cardiac phase (ED or ES)."""

    patient_id: str
    phase: Literal["ED", "ES"]
    lv_volume_ml: float
    rv_volume_ml: float
    myo_volume_ml: float
    myo_mass_g: float
    myo_density_g_per_ml: float = 1.05
    num_slices: int
    lv_active_slices: int
    rv_active_slices: int
    myo_active_slices: int
    slice_thickness_mm: float
    in_plane_spacing_mm: tuple[float, float]


class StudyQuantification(BaseModel):
    """Paired ED/ES functional indices for a patient study."""

    patient_id: str
    group: str = "UNKNOWN"
    split: str = "custom"
    ed: PhaseQuantification
    es: PhaseQuantification
    lv_sv_ml: float
    lv_ef_pct: float
    rv_sv_ml: float
    rv_ef_pct: float
    myo_mass_mean_g: float
    myo_mass_rel_diff: float


class QualityCheckItem(BaseModel):
    """Individual interpretable quality-control signal."""

    name: str
    value: float
    threshold: str
    passed: bool
    severity: Literal["info", "warn", "fail"]
    detail: str


class QualityReport(BaseModel):
    """Measurement-aware quality control report for a paired ED/ES study."""

    patient_id: str
    status: QualityStatus
    ma_qc_risk_score: float = Field(..., ge=0.0, le=1.0)
    confidence_risk_score: float = Field(..., ge=0.0, le=1.0)
    reasons: list[str] = Field(default_factory=list)
    features: dict[str, float] = Field(default_factory=dict)
    checks: list[QualityCheckItem] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)
