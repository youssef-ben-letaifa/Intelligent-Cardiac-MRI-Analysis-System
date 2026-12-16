"""Export machine-readable JSON study reports and CSV tables."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from cardioquant.types import QualityReport, StudyQuantification


def export_study_report_json(
    quant: StudyQuantification,
    qc: QualityReport,
    output_path: Path,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Write a complete per-patient quantitative and QC report to JSON."""
    payload: dict[str, Any] = {
        "disclaimer": "Research-use only. Not a certified medical device or diagnostic output.",
        "quantification": quant.model_dump(),
        "quality_control": qc.model_dump(),
    }
    if extra_metadata:
        payload["provenance"] = extra_metadata

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target


def export_summary_csv(rows: list[dict[str, Any]], output_path: Path) -> Path:
    """Write a flat tabular CSV from a list of metric/study dictionaries."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(target, index=False)
    return target
