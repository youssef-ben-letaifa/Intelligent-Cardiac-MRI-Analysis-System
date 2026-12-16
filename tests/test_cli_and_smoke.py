"""CLI and end-to-end happy-path smoke tests on synthetic NIfTI volumes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from cardioquant.cli import app
from scripts.create_synthetic_example import main as create_synthetic_main

runner = CliRunner()


def test_cli_quantify_on_synthetic_masks(tmp_path: Path) -> None:
    create_synthetic_main()
    ed_gt = Path("examples/synthetic_study/patient_syn_ed_gt.nii.gz")
    es_gt = Path("examples/synthetic_study/patient_syn_es_gt.nii.gz")
    out_json = tmp_path / "quant.json"

    res = runner.invoke(
        app,
        [
            "quantify",
            "--ed-mask",
            str(ed_gt),
            "--es-mask",
            str(es_gt),
            "--patient-id",
            "syn_001",
            "--output-json",
            str(out_json),
        ],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["patient_id"] == "syn_001"
    assert 35.0 < data["lv_ef_pct"] < 80.0


def test_cli_report_end_to_end_with_monai_bundle(tmp_path: Path) -> None:
    bundle_pt = Path("artifacts/pretrained/ventricular_short_axis_3label/models/model.pt")
    if not bundle_pt.is_file():
        pytest.skip("Pretrained MONAI bundle not downloaded locally.")

    create_synthetic_main()
    ed_img = Path("examples/synthetic_study/patient_syn_ed.nii.gz")
    es_img = Path("examples/synthetic_study/patient_syn_es.nii.gz")
    out_dir = tmp_path / "syn_report"

    res = runner.invoke(
        app,
        [
            "report",
            "--ed",
            str(ed_img),
            "--es",
            str(es_img),
            "--output-dir",
            str(out_dir),
            "--patient-id",
            "syn_001",
            "--mode",
            "baseline",
        ],
    )
    assert res.exit_code == 0, res.output
    assert (out_dir / "syn_001_ed_mask.nii.gz").is_file()
    assert (out_dir / "syn_001_es_mask.nii.gz").is_file()
    assert (out_dir / "syn_001_qa_overlay.png").is_file()
    report_json = json.loads((out_dir / "syn_001_report.json").read_text(encoding="utf-8"))
    assert "quantification" in report_json and "quality_control" in report_json
