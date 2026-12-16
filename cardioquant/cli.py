"""CardioQuant command-line interface."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import typer

from cardioquant.inference import predict_volume
from cardioquant.io import (
    discover_acdc_patients,
    load_nifti_volume,
    remap_canonical_to_acdc,
    save_nifti_mask,
    write_manifest_csv,
)
from cardioquant.models import load_monai_bundle_model
from cardioquant.quality_control import CalibratedMAQCModel, score_study_qc
from cardioquant.quantification import compute_phase_measurements, compute_study_measurements
from cardioquant.reporting import export_study_report_json
from cardioquant.visualization import render_study_qa_overlay

app = typer.Typer(
    name="cardioquant",
    help="Reproducible cardiac MRI segmentation, quantification, and MA-QC CLI.",
    no_args_is_help=True,
)


@app.command()
def manifest(
    dataset_root: Path = typer.Option(
        Path("ACDC database"), help="Root directory of ACDC dataset."
    ),
    output: Path = typer.Option(
        Path("outputs/acdc_manifest.csv"), help="Output manifest CSV path."
    ),
) -> None:
    """Build a patient-level dataset manifest with zero split leakage."""
    records = discover_acdc_patients(dataset_root)
    out = write_manifest_csv(records, output)
    typer.echo(f"Wrote {len(records)} patient records to {out}")


@app.command()
def infer(
    image: Path = typer.Option(..., exists=True, help="Input 3D short-axis NIfTI volume."),
    output_mask: Path = typer.Option(..., help="Output canonical segmentation NIfTI path."),
    patient_id: str = typer.Option("study_001", help="Patient or study identifier."),
    phase: Literal["ED", "ES"] = typer.Option("ED", help="Cardiac phase label."),
    mode: Literal["baseline", "tta4"] = typer.Option("tta4", help="Inference mode."),
    fov_normalize: bool = typer.Option(
        False, help="Enable reversible 2D in-plane FOV normalization."
    ),
    bundle_dir: Path = typer.Option(
        Path("artifacts/pretrained"), help="Directory containing MONAI bundle."
    ),
    acdc_labels: bool = typer.Option(
        False, help="Export mask using ACDC labels (1=RV, 2=MYO, 3=LV)."
    ),
) -> None:
    """Segment a single 3D short-axis cardiac MRI volume and save a geometry-matched NIfTI mask."""
    img, meta = load_nifti_volume(image)
    bundle = load_monai_bundle_model(bundle_dir=bundle_dir)
    out = predict_volume(
        img,
        meta,
        bundle,
        patient_id=patient_id,
        phase=phase,
        mode=mode,
        fov_normalize=fov_normalize,
    )
    mask_to_save = remap_canonical_to_acdc(out.mask) if acdc_labels else out.mask
    saved = save_nifti_mask(mask_to_save, meta, output_mask)
    typer.echo(
        f"Saved mask to {saved} | mode={mode} | tta_disagreement={out.tta_disagreement:.4f} | "
        f"runtime={out.runtime_sec:.2f}s"
    )


@app.command()
def quantify(
    ed_mask: Path = typer.Option(..., exists=True, help="Canonical ED segmentation NIfTI mask."),
    es_mask: Path | None = typer.Option(None, exists=True, help="Optional canonical ES mask."),
    patient_id: str = typer.Option("study_001", help="Patient identifier."),
    output_json: Path | None = typer.Option(None, help="Optional JSON output path."),
    myo_density: float = typer.Option(1.05, help="Myocardial tissue density in g/mL."),
) -> None:
    """Compute physical volumes, ejection fraction, and myocardial mass from segmentation masks."""
    ed_arr, ed_meta = load_nifti_volume(ed_mask)
    if es_mask is None:
        phase_q = compute_phase_measurements(
            ed_arr.astype("uint8"),
            ed_meta.spacing_mm,
            patient_id=patient_id,
            phase="ED",
            myo_density_g_per_ml=myo_density,
        )
        payload = phase_q.model_dump()
    else:
        es_arr, es_meta = load_nifti_volume(es_mask)
        study_q = compute_study_measurements(
            ed_arr.astype("uint8"),
            es_arr.astype("uint8"),
            ed_meta.spacing_mm,
            es_meta.spacing_mm,
            patient_id=patient_id,
            myo_density_g_per_ml=myo_density,
        )
        payload = study_q.model_dump()

    text = json.dumps(payload, indent=2)
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(text, encoding="utf-8")
        typer.echo(f"Wrote quantification JSON to {output_json}")
    else:
        typer.echo(text)


@app.command()
def report(
    ed: Path = typer.Option(..., exists=True, help="Input ED 3D short-axis NIfTI volume."),
    es: Path = typer.Option(..., exists=True, help="Input ES 3D short-axis NIfTI volume."),
    output_dir: Path = typer.Option(
        Path("outputs/study_report"), help="Output directory for masks, QA, and JSON."
    ),
    patient_id: str = typer.Option("study_001", help="Patient identifier."),
    mode: Literal["baseline", "tta4"] = typer.Option("tta4", help="Inference mode."),
    fov_normalize: bool = typer.Option(
        False, help="Enable reversible 2D in-plane FOV normalization."
    ),
    bundle_dir: Path = typer.Option(Path("artifacts/pretrained"), help="MONAI bundle directory."),
    calibrator_json: Path | None = typer.Option(
        None, help="Optional dev-calibrated MA-QC weights JSON."
    ),
) -> None:
    """Run end-to-end segmentation, quantification, MA-QC, and QA overlay generation."""
    ed_img, ed_meta = load_nifti_volume(ed)
    es_img, es_meta = load_nifti_volume(es)
    bundle = load_monai_bundle_model(bundle_dir=bundle_dir)

    ed_out = predict_volume(
        ed_img,
        ed_meta,
        bundle,
        patient_id=patient_id,
        phase="ED",
        mode=mode,
        fov_normalize=fov_normalize,
    )
    es_out = predict_volume(
        es_img,
        es_meta,
        bundle,
        patient_id=patient_id,
        phase="ES",
        mode=mode,
        fov_normalize=fov_normalize,
    )

    quant = compute_study_measurements(
        ed_out.mask,
        es_out.mask,
        ed_meta.spacing_mm,
        es_meta.spacing_mm,
        patient_id=patient_id,
    )
    calibrator = (
        CalibratedMAQCModel.from_json(calibrator_json)
        if calibrator_json and calibrator_json.is_file()
        else None
    )
    qc = score_study_qc(ed_out, es_out, quant, calibrator=calibrator)

    output_dir.mkdir(parents=True, exist_ok=True)
    ed_mask_path = save_nifti_mask(
        ed_out.mask, ed_meta, output_dir / f"{patient_id}_ed_mask.nii.gz"
    )
    es_mask_path = save_nifti_mask(
        es_out.mask, es_meta, output_dir / f"{patient_id}_es_mask.nii.gz"
    )
    qa_path = render_study_qa_overlay(
        ed_img, es_img, ed_out, es_out, qc, output_dir / f"{patient_id}_qa_overlay.png"
    )
    json_path = export_study_report_json(
        quant,
        qc,
        output_dir / f"{patient_id}_report.json",
        extra_metadata={
            "bundle_name": bundle.bundle_name,
            "bundle_version": bundle.bundle_version,
            "model_sha256": bundle.model_sha256,
            "inference_mode": mode,
            "fov_normalize": fov_normalize,
            "ed_mask_path": str(ed_mask_path),
            "es_mask_path": str(es_mask_path),
            "qa_overlay_path": str(qa_path),
        },
    )
    typer.echo(
        f"{patient_id} | LVEF={quant.lv_ef_pct:.1f}% | EDV={quant.ed.lv_volume_ml:.1f}mL | "
        f"ESV={quant.es.lv_volume_ml:.1f}mL | QC={qc.status} "
        f"(risk={qc.ma_qc_risk_score:.3f}) | {json_path}"
    )


@app.command()
def evaluate(
    dataset_root: Path = typer.Option(Path("ACDC database"), help="ACDC dataset root."),
    split: Literal["dev", "test", "all"] = typer.Option("test", help="Patient split to evaluate."),
    mode: Literal["baseline", "tta4"] = typer.Option("tta4", help="Inference mode."),
    fov_normalize: bool = typer.Option(
        False, help="Enable reversible 2D in-plane FOV normalization."
    ),
    output_dir: Path = typer.Option(Path("outputs/eval_cli"), help="Output directory."),
    bundle_dir: Path = typer.Option(Path("artifacts/pretrained"), help="MONAI bundle directory."),
    calibrator_json: Path | None = typer.Option(
        None, help="Optional dev-calibrated MA-QC weights JSON."
    ),
    max_patients: int | None = typer.Option(
        None, help="Optional cap on number of patients for quick checks."
    ),
) -> None:
    """Evaluate segmentation, clinical agreement, and MA-QC on ACDC splits."""
    import pandas as pd

    from cardioquant.evaluation import (
        compute_agreement_stats,
        compute_volume_segmentation_metrics,
        evaluate_qc_methods,
    )
    from cardioquant.io import load_acdc_phase
    from cardioquant.reporting import export_summary_csv

    records = discover_acdc_patients(dataset_root)
    if split != "all":
        records = [r for r in records if r.split == split]
    if max_patients is not None:
        records = records[:max_patients]

    bundle = load_monai_bundle_model(bundle_dir=bundle_dir)
    calibrator = (
        CalibratedMAQCModel.from_json(calibrator_json)
        if calibrator_json and calibrator_json.is_file()
        else None
    )

    seg_rows: list[dict[str, object]] = []
    study_rows: list[dict[str, object]] = []

    for rec in records:
        ed = load_acdc_phase(rec, "ED")
        es = load_acdc_phase(rec, "ES")
        if ed.ground_truth is None or es.ground_truth is None:
            continue

        ed_out = predict_volume(
            ed.image,
            ed.metadata,
            bundle,
            rec.patient_id,
            "ED",
            mode=mode,
            fov_normalize=fov_normalize,
        )
        es_out = predict_volume(
            es.image,
            es.metadata,
            bundle,
            rec.patient_id,
            "ES",
            mode=mode,
            fov_normalize=fov_normalize,
        )
        pred_q = compute_study_measurements(
            ed_out.mask,
            es_out.mask,
            ed.metadata.spacing_mm,
            es.metadata.spacing_mm,
            rec.patient_id,
            rec.group,
            rec.split,
        )
        gt_q = compute_study_measurements(
            ed.ground_truth,
            es.ground_truth,
            ed.metadata.spacing_mm,
            es.metadata.spacing_mm,
            rec.patient_id,
            rec.group,
            rec.split,
        )
        qc = score_study_qc(ed_out, es_out, pred_q, calibrator=calibrator)

        ed_seg = compute_volume_segmentation_metrics(
            ed_out.mask, ed.ground_truth, ed.metadata.spacing_mm
        )
        es_seg = compute_volume_segmentation_metrics(
            es_out.mask, es.ground_truth, es.metadata.spacing_mm
        )
        for ph, metrics in [("ED", ed_seg), ("ES", es_seg)]:
            for row in metrics:
                seg_rows.append(
                    {
                        "patient_id": rec.patient_id,
                        "group": rec.group,
                        "split": rec.split,
                        "phase": ph,
                        **row,
                    }
                )

        min_dice = min(float(r["dice"]) for r in ed_seg + es_seg)
        ef_err = abs(pred_q.lv_ef_pct - gt_q.lv_ef_pct)
        study_rows.append(
            {
                "patient_id": rec.patient_id,
                "group": rec.group,
                "split": rec.split,
                "pred_lv_edv_ml": pred_q.ed.lv_volume_ml,
                "gt_lv_edv_ml": gt_q.ed.lv_volume_ml,
                "pred_lv_esv_ml": pred_q.es.lv_volume_ml,
                "gt_lv_esv_ml": gt_q.es.lv_volume_ml,
                "pred_lv_ef_pct": pred_q.lv_ef_pct,
                "gt_lv_ef_pct": gt_q.lv_ef_pct,
                "lv_ef_abs_err": ef_err,
                "min_structure_dice": min_dice,
                "qc_status": qc.status,
                "ma_qc_risk_score": qc.ma_qc_risk_score,
                "rule_ma_qc_risk_score": qc.extra["rule_ma_qc_risk_score"],
                "confidence_risk_score": qc.confidence_risk_score,
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    export_summary_csv(seg_rows, output_dir / "segmentation_metrics.csv")
    export_summary_csv(study_rows, output_dir / "study_metrics.csv")

    sdf = pd.DataFrame(study_rows)
    ef_stats = compute_agreement_stats(
        sdf["pred_lv_ef_pct"].to_numpy(), sdf["gt_lv_ef_pct"].to_numpy()
    )
    y_fail = (
        ((sdf["lv_ef_abs_err"] > 5.0) | (sdf["min_structure_dice"] < 0.80)).astype(int).to_numpy()
    )
    qc_comp = evaluate_qc_methods(
        y_fail,
        sdf["lv_ef_abs_err"].to_numpy(),
        sdf["min_structure_dice"].to_numpy(),
        {
            "calibrated_ma_qc": sdf["ma_qc_risk_score"].to_numpy(),
            "rule_ma_qc": sdf["rule_ma_qc_risk_score"].to_numpy(),
            "confidence_baseline": sdf["confidence_risk_score"].to_numpy(),
        },
    )
    export_summary_csv(qc_comp, output_dir / "qc_comparison.csv")
    typer.echo(
        f"Evaluated {len(sdf)} patients ({split}) | LV EF MAE={ef_stats['mae']:.2f}% | "
        f"LoA=[{ef_stats['loa_lower']:+.1f}, {ef_stats['loa_upper']:+.1f}]% | {output_dir}"
    )


if __name__ == "__main__":
    app()
