"""Patient-level dataset manifest serialization and validation."""

from __future__ import annotations

import csv
from pathlib import Path

from cardioquant.types import PatientStudyRecord

MANIFEST_COLUMNS = [
    "patient_id",
    "split",
    "group",
    "ed_frame",
    "es_frame",
    "nb_frames",
    "height_cm",
    "weight_kg",
    "ed_image_path",
    "ed_gt_path",
    "es_image_path",
    "es_gt_path",
]


def write_manifest_csv(records: list[PatientStudyRecord], output_path: Path) -> Path:
    """Write patient-level study manifest CSV after verifying zero split leakage."""
    splits_by_patient: dict[str, set[str]] = {}
    for rec in records:
        splits_by_patient.setdefault(rec.patient_id, set()).add(rec.split)
    leaked = [pid for pid, splits in splits_by_patient.items() if len(splits) > 1]
    if leaked:
        raise ValueError(f"Patient-level split leakage detected for IDs: {leaked}")

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for rec in records:
            writer.writerow(
                {
                    "patient_id": rec.patient_id,
                    "split": rec.split,
                    "group": rec.group,
                    "ed_frame": rec.ed_frame,
                    "es_frame": rec.es_frame,
                    "nb_frames": rec.nb_frames,
                    "height_cm": "" if rec.height_cm is None else rec.height_cm,
                    "weight_kg": "" if rec.weight_kg is None else rec.weight_kg,
                    "ed_image_path": str(rec.ed_image_path),
                    "ed_gt_path": "" if rec.ed_gt_path is None else str(rec.ed_gt_path),
                    "es_image_path": str(rec.es_image_path),
                    "es_gt_path": "" if rec.es_gt_path is None else str(rec.es_gt_path),
                }
            )
    return target


def load_manifest_csv(manifest_path: Path) -> list[PatientStudyRecord]:
    """Load and validate a patient-level study manifest CSV."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {path}")

    records: list[PatientStudyRecord] = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            records.append(
                PatientStudyRecord(
                    patient_id=row["patient_id"],
                    split=row["split"],  # type: ignore[arg-type]
                    group=row["group"],
                    ed_frame=int(row["ed_frame"]),
                    es_frame=int(row["es_frame"]),
                    nb_frames=int(row["nb_frames"]),
                    height_cm=float(row["height_cm"]) if row["height_cm"] else None,
                    weight_kg=float(row["weight_kg"]) if row["weight_kg"] else None,
                    ed_image_path=Path(row["ed_image_path"]),
                    ed_gt_path=Path(row["ed_gt_path"]) if row["ed_gt_path"] else None,
                    es_image_path=Path(row["es_image_path"]),
                    es_gt_path=Path(row["es_gt_path"]) if row["es_gt_path"] else None,
                )
            )
    return records
