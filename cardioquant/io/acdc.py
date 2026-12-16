"""ACDC dataset boundary reader, label reconciliation, and M&Ms guard."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np

from cardioquant.io.nifti import check_alignment, load_nifti_volume
from cardioquant.types import CardiacVolume, LabelId, PatientStudyRecord


def remap_acdc_to_canonical(mask: np.ndarray) -> np.ndarray:
    """Remap ACDC labels (1=RV, 2=MYO, 3=LV) to canonical (1=LV, 2=MYO, 3=RV)."""
    raw = np.rint(mask).astype(np.int32)
    unique_vals = set(np.unique(raw).tolist())
    allowed = {0, 1, 2, 3}
    unexpected = unique_vals - allowed
    if unexpected:
        raise ValueError(f"Unexpected ACDC mask label IDs: {sorted(unexpected)}")

    out = np.zeros_like(raw, dtype=np.uint8)
    out[raw == 3] = int(LabelId.LV_POOL)
    out[raw == 2] = int(LabelId.MYOCARDIUM)
    out[raw == 1] = int(LabelId.RV_POOL)
    return out


def remap_canonical_to_acdc(mask: np.ndarray) -> np.ndarray:
    """Remap canonical labels (1=LV, 2=MYO, 3=RV) back to ACDC convention."""
    raw = np.rint(mask).astype(np.int32)
    out = np.zeros_like(raw, dtype=np.uint8)
    out[raw == int(LabelId.LV_POOL)] = 3
    out[raw == int(LabelId.MYOCARDIUM)] = 2
    out[raw == int(LabelId.RV_POOL)] = 1
    return out


def parse_info_cfg(cfg_path: Path) -> dict[str, str]:
    """Parse an ACDC Info.cfg key-value file."""
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing ACDC Info.cfg at {cfg_path}")
    parsed: dict[str, str] = {}
    for line in cfg_path.read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        parsed[key.strip()] = value.strip()
    for required in ("ED", "ES", "Group", "NbFrame"):
        if required not in parsed:
            raise ValueError(f"Missing required key '{required}' in {cfg_path}")
    return parsed


def _optional_float(value: str | None) -> float | None:
    if value is None or not value:
        return None
    return float(value)


def discover_acdc_patients(dataset_root: Path) -> list[PatientStudyRecord]:
    """Discover ACDC training (dev) and testing (test) patients without split overlap."""
    root = Path(dataset_root)
    if not root.is_dir():
        raise FileNotFoundError(f"ACDC dataset root does not exist: {root}")

    split_map: tuple[tuple[str, Literal["dev", "test"]], ...] = (
        ("training", "dev"),
        ("testing", "test"),
    )
    records: list[PatientStudyRecord] = []
    seen_ids: dict[str, str] = {}

    for folder_name, split_name in split_map:
        split_dir = root / folder_name
        if not split_dir.is_dir():
            continue
        for patient_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            pid = patient_dir.name
            if pid in seen_ids:
                raise ValueError(
                    f"Patient ID {pid} appears in both {seen_ids[pid]} and {split_name}."
                )
            seen_ids[pid] = split_name

            cfg = parse_info_cfg(patient_dir / "Info.cfg")
            ed_frame = int(cfg["ED"])
            es_frame = int(cfg["ES"])
            nb_frames = int(cfg["NbFrame"])

            ed_img = patient_dir / f"{pid}_frame{ed_frame:02d}.nii.gz"
            es_img = patient_dir / f"{pid}_frame{es_frame:02d}.nii.gz"
            if not ed_img.is_file() or not es_img.is_file():
                raise FileNotFoundError(f"Missing ED/ES NIfTI volume for {pid} in {patient_dir}")

            ed_gt_candidate = patient_dir / f"{pid}_frame{ed_frame:02d}_gt.nii.gz"
            es_gt_candidate = patient_dir / f"{pid}_frame{es_frame:02d}_gt.nii.gz"

            records.append(
                PatientStudyRecord(
                    patient_id=pid,
                    split=split_name,
                    group=cfg["Group"],
                    ed_frame=ed_frame,
                    es_frame=es_frame,
                    nb_frames=nb_frames,
                    height_cm=_optional_float(cfg.get("Height")),
                    weight_kg=_optional_float(cfg.get("Weight")),
                    ed_image_path=ed_img,
                    ed_gt_path=ed_gt_candidate if ed_gt_candidate.is_file() else None,
                    es_image_path=es_img,
                    es_gt_path=es_gt_candidate if es_gt_candidate.is_file() else None,
                )
            )

    if not records:
        raise FileNotFoundError(
            f"No patient directories found under {root / 'training'} or {root / 'testing'}."
        )
    return records


def load_acdc_phase(
    record: PatientStudyRecord,
    phase: Literal["ED", "ES"],
) -> CardiacVolume:
    """Load one ACDC phase volume and canonicalized ground-truth mask if present."""
    img_path = record.ed_image_path if phase == "ED" else record.es_image_path
    gt_path = record.ed_gt_path if phase == "ED" else record.es_gt_path
    frame_idx = record.ed_frame if phase == "ED" else record.es_frame

    image, meta = load_nifti_volume(img_path)
    gt_canonical: np.ndarray | None = None
    if gt_path is not None:
        raw_gt, gt_meta = load_nifti_volume(gt_path)
        check_alignment(meta, gt_meta)
        gt_canonical = remap_acdc_to_canonical(raw_gt)

    return CardiacVolume(
        patient_id=record.patient_id,
        phase=phase,
        frame_index=frame_idx,
        image=image,
        metadata=meta,
        ground_truth=gt_canonical,
        group=record.group,
        split=record.split,
    )


def check_mnms_directory(mnms_root: Path) -> None:
    """Fail with an actionable error when the gated M&Ms dataset is not locally staged."""
    root = Path(mnms_root)
    if not root.exists():
        raise FileNotFoundError(
            f"M&Ms directory not found at {root}. The M&Ms dataset requires registration "
            "and a data-access agreement at https://www.ub.edu/mnms/ and is not bundled."
        )
    csv_candidates = list(root.glob("*.csv"))
    if not csv_candidates:
        raise FileNotFoundError(
            f"M&Ms directory {root} contains no metadata CSV (expected vendor/centre CSV "
            "from the official M&Ms challenge archive)."
        )
