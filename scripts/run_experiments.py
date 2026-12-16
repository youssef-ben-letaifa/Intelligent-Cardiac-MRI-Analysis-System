"""Run CardioQuant Phase 7 experiments: dev calibration, locked test eval, and ablations."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from cardioquant.evaluation import (
    bootstrap_metric_ci,
    compute_agreement_stats,
    compute_risk_coverage_curve,
    compute_volume_segmentation_metrics,
    evaluate_qc_methods,
)
from cardioquant.inference import predict_volume
from cardioquant.io import discover_acdc_patients, load_acdc_phase
from cardioquant.models import load_monai_bundle_model
from cardioquant.quality_control import (
    CalibratedMAQCModel,
    extract_qc_features,
    score_study_qc,
)
from cardioquant.quality_control.scorer import CALIBRATED_FEATURE_NAMES
from cardioquant.quantification import compute_study_measurements
from cardioquant.reporting import export_summary_csv
from cardioquant.types import PatientStudyRecord
from cardioquant.visualization import (
    plot_bland_altman,
    plot_risk_coverage,
    plot_subgroup_dice,
    render_failure_gallery,
    render_study_qa_overlay,
)

ANATOMY_MASS_FEATURES = [
    "max_fragment_fraction",
    "internal_slice_gaps",
    "max_slice_area_jump",
    "min_lv_myo_contact",
    "myo_mass_rel_diff",
    "lv_ef_invalid",
    "rv_ef_invalid",
]

UNCERTAINTY_FEATURES = [
    "max_fg_entropy",
    "mean_margin_uncertainty",
    "tta_disagreement_mean",
    "tta_disagreement_max",
]


def _run_cohort(
    records: list[PatientStudyRecord],
    bundle: Any,
    mode: str,
    fov_normalize: bool = False,
    calibrator: CalibratedMAQCModel | None = None,
    qa_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, float]], list[dict[str, Any]]]:
    """Run inference, quantification, MA-QC, and metrics across a patient list."""
    seg_rows: list[dict[str, Any]] = []
    study_rows: list[dict[str, Any]] = []
    feature_dicts: list[dict[str, float]] = []
    failure_candidates: list[dict[str, Any]] = []

    for idx, rec in enumerate(records):
        ed = load_acdc_phase(rec, "ED")
        es = load_acdc_phase(rec, "ES")
        assert ed.ground_truth is not None and es.ground_truth is not None

        ed_out = predict_volume(
            ed.image,
            ed.metadata,
            bundle,
            rec.patient_id,
            "ED",
            mode=mode,  # type: ignore[arg-type]
            fov_normalize=fov_normalize,
        )
        es_out = predict_volume(
            es.image,
            es.metadata,
            bundle,
            rec.patient_id,
            "ES",
            mode=mode,  # type: ignore[arg-type]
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
        feats = extract_qc_features(ed_out, es_out, pred_q)
        feature_dicts.append(feats)

        ed_seg = compute_volume_segmentation_metrics(
            ed_out.mask, ed.ground_truth, ed.metadata.spacing_mm
        )
        es_seg = compute_volume_segmentation_metrics(
            es_out.mask, es.ground_truth, es.metadata.spacing_mm
        )
        for ph, metrics, rt in [
            ("ED", ed_seg, ed_out.runtime_sec),
            ("ES", es_seg, es_out.runtime_sec),
        ]:
            for m in metrics:
                seg_rows.append(
                    {
                        "patient_id": rec.patient_id,
                        "group": rec.group,
                        "split": rec.split,
                        "phase": ph,
                        "runtime_sec": rt,
                        **m,
                    }
                )

        min_dice = min(float(r["dice"]) for r in ed_seg + es_seg)
        mean_dice = float(np.mean([float(r["dice"]) for r in ed_seg + es_seg]))
        ef_err = abs(pred_q.lv_ef_pct - gt_q.lv_ef_pct)
        edv_err = abs(pred_q.ed.lv_volume_ml - gt_q.ed.lv_volume_ml)
        esv_err = abs(pred_q.es.lv_volume_ml - gt_q.es.lv_volume_ml)
        lvm_err = abs(pred_q.myo_mass_mean_g - gt_q.myo_mass_mean_g)

        study_rows.append(
            {
                "patient_id": rec.patient_id,
                "group": rec.group,
                "split": rec.split,
                "in_plane_mm": ed.metadata.spacing_mm[0],
                "slice_mm": ed.metadata.spacing_mm[2],
                "shape_h": ed.metadata.shape[0],
                "shape_w": ed.metadata.shape[1],
                "pred_lv_edv_ml": pred_q.ed.lv_volume_ml,
                "gt_lv_edv_ml": gt_q.ed.lv_volume_ml,
                "pred_lv_esv_ml": pred_q.es.lv_volume_ml,
                "gt_lv_esv_ml": gt_q.es.lv_volume_ml,
                "pred_lv_ef_pct": pred_q.lv_ef_pct,
                "gt_lv_ef_pct": gt_q.lv_ef_pct,
                "pred_rv_edv_ml": pred_q.ed.rv_volume_ml,
                "gt_rv_edv_ml": gt_q.ed.rv_volume_ml,
                "pred_rv_esv_ml": pred_q.es.rv_volume_ml,
                "gt_rv_esv_ml": gt_q.es.rv_volume_ml,
                "pred_rv_ef_pct": pred_q.rv_ef_pct,
                "gt_rv_ef_pct": gt_q.rv_ef_pct,
                "pred_lvm_g": pred_q.myo_mass_mean_g,
                "gt_lvm_g": gt_q.myo_mass_mean_g,
                "lv_ef_abs_err": ef_err,
                "lv_edv_abs_err": edv_err,
                "lv_esv_abs_err": esv_err,
                "lvm_abs_err": lvm_err,
                "min_structure_dice": min_dice,
                "mean_dice": mean_dice,
                "is_fail": int(ef_err > 5.0 or min_dice < 0.80),
                "qc_status": qc.status,
                "ma_qc_risk_score": qc.ma_qc_risk_score,
                "rule_ma_qc_risk_score": qc.extra["rule_ma_qc_risk_score"],
                "confidence_risk_score": qc.confidence_risk_score,
                "myo_mass_rel_diff": feats["myo_mass_rel_diff"],
                "tta_disagreement_max": feats["tta_disagreement_max"],
                "min_lv_myo_contact": feats["min_lv_myo_contact"],
            }
        )

        # Save mid-slice snapshot candidate for failure gallery & selective QA overlays
        mid_z = es.image.shape[2] // 2
        failure_candidates.append(
            {
                "patient_id": rec.patient_id,
                "min_dice": min_dice,
                "ef_err": ef_err,
                "qc_status": qc.status,
                "image": es.image[:, :, mid_z],
                "pred": es_out.mask[:, :, mid_z],
                "gt": es.ground_truth[:, :, mid_z],
                "title": (
                    f"{rec.patient_id} ({rec.group}) ES | minDice={min_dice:.2f} | "
                    f"EFerr={ef_err:.1f}% | {qc.status}"
                ),
            }
        )
        if qa_dir is not None and idx < 6:
            render_study_qa_overlay(
                ed.image,
                es.image,
                ed_out,
                es_out,
                qc,
                qa_dir / f"{rec.patient_id}_qa.png",
                ed_gt=ed.ground_truth,
                es_gt=es.ground_truth,
            )

    return pd.DataFrame(seg_rows), pd.DataFrame(study_rows), feature_dicts, failure_candidates


def _dev_kfold_cv(
    study_df: pd.DataFrame,
    feature_dicts: list[dict[str, float]],
    feature_names: list[str],
) -> tuple[np.ndarray, float, float]:
    """Run 5-fold patient-level stratified CV on dev split."""
    x = np.array([[f[k] for k in feature_names] for f in feature_dicts], dtype=np.float64)
    y = study_df["is_fail"].to_numpy(dtype=np.int32)
    groups = study_df["group"].to_numpy()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, va in skf.split(x, groups):
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(x[tr])
        x_va = scaler.transform(x[va])
        clf = LogisticRegression(class_weight="balanced", C=0.5, max_iter=1000, random_state=42)
        clf.fit(x_tr, y[tr])
        oof[va] = clf.predict_proba(x_va)[:, 1]
    return oof, float(roc_auc_score(y, oof)), float(average_precision_score(y, oof))


def _fit_subset_and_score(
    dev_feats: list[dict[str, float]],
    dev_y: np.ndarray,
    test_feats: list[dict[str, float]],
    feature_names: list[str],
) -> np.ndarray:
    x_tr = np.array([[f[k] for k in feature_names] for f in dev_feats], dtype=np.float64)
    x_te = np.array([[f[k] for k in feature_names] for f in test_feats], dtype=np.float64)
    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(x_tr)
    x_te_s = scaler.transform(x_te)
    clf = LogisticRegression(class_weight="balanced", C=0.5, max_iter=1000, random_state=42)
    clf.fit(x_tr_s, dev_y)
    return clf.predict_proba(x_te_s)[:, 1]


def _summarize_clinical(df: pd.DataFrame) -> list[dict[str, Any]]:
    pairs = [
        ("LV EDV (mL)", "pred_lv_edv_ml", "gt_lv_edv_ml"),
        ("LV ESV (mL)", "pred_lv_esv_ml", "gt_lv_esv_ml"),
        ("LV EF (%)", "pred_lv_ef_pct", "gt_lv_ef_pct"),
        ("LV Mass (g)", "pred_lvm_g", "gt_lvm_g"),
        ("RV EDV (mL)", "pred_rv_edv_ml", "gt_rv_edv_ml"),
        ("RV ESV (mL)", "pred_rv_esv_ml", "gt_rv_esv_ml"),
        ("RV EF (%)", "pred_rv_ef_pct", "gt_rv_ef_pct"),
    ]
    rows: list[dict[str, Any]] = []
    for metric_name, pcol, gcol in pairs:
        p = df[pcol].to_numpy(dtype=float)
        g = df[gcol].to_numpy(dtype=float)
        stats = compute_agreement_stats(p, g)
        mae, mae_lo, mae_hi = bootstrap_metric_ci(np.abs(p - g), np.mean)
        bias, bias_lo, bias_hi = bootstrap_metric_ci(p - g, np.mean)
        rows.append(
            {
                "metric": metric_name,
                **stats,
                "mae_ci95_lo": mae_lo,
                "mae_ci95_hi": mae_hi,
                "bias_ci95_lo": bias_lo,
                "bias_ci95_hi": bias_hi,
            }
        )
    return rows


def main() -> int:
    t_start = time.perf_counter()
    out_root = Path("outputs/experiments")
    gen_dir = Path("paper/generated")
    out_root.mkdir(parents=True, exist_ok=True)
    gen_dir.mkdir(parents=True, exist_ok=True)

    records = discover_acdc_patients(Path("ACDC database"))
    dev_records = [r for r in records if r.split == "dev"]
    test_records = [r for r in records if r.split == "test"]
    bundle = load_monai_bundle_model(Path("artifacts/pretrained"))

    print(f"Running dev split (n={len(dev_records)}) with 4-view dihedral TTA...")
    dev_seg, dev_study, dev_feats, _ = _run_cohort(dev_records, bundle, mode="tta4")
    dev_seg.to_csv(out_root / "dev_tta4_seg.csv", index=False)
    dev_study.to_csv(out_root / "dev_tta4_study.csv", index=False)

    # 5-fold patient-level CV on dev
    oof_scores, cv_auroc, cv_auprc = _dev_kfold_cv(
        dev_study, dev_feats, list(CALIBRATED_FEATURE_NAMES)
    )
    dev_conf_auroc = float(roc_auc_score(dev_study["is_fail"], dev_study["confidence_risk_score"]))
    print(
        f"Dev 5-fold CV MA-QC AUROC={cv_auroc:.4f} (AUPRC={cv_auprc:.4f}) "
        f"vs Confidence AUROC={dev_conf_auroc:.4f}"
    )

    # Fit final MA-QC calibrator strictly on dev
    calibrator = CalibratedMAQCModel.fit(dev_feats, dev_study["is_fail"].tolist())
    calibrator.to_json(Path("configs/ma_qc_weights.json"))

    print(f"Running locked test split (n={len(test_records)}) baseline (1-view)...")
    test_base_seg, test_base_study, _, _ = _run_cohort(
        test_records, bundle, mode="baseline", calibrator=calibrator
    )
    test_base_seg.to_csv(out_root / "test_baseline_seg.csv", index=False)
    test_base_study.to_csv(out_root / "test_baseline_study.csv", index=False)

    print(f"Running locked test split (n={len(test_records)}) with 4-view TTA + MA-QC...")
    test_tta_seg, test_tta_study, test_feats, fail_cands = _run_cohort(
        test_records,
        bundle,
        mode="tta4",
        calibrator=calibrator,
        qa_dir=out_root / "qa_overlays",
    )
    test_tta_seg.to_csv(out_root / "test_tta4_seg.csv", index=False)
    test_tta_study.to_csv(out_root / "test_tta4_study.csv", index=False)

    # Ablation A: Reversible 2D FOV normalization on oversized ACDC patients (>256px)
    dev_oversized_pids = set(
        dev_study[(dev_study["shape_h"] > 256) | (dev_study["shape_w"] > 256)]["patient_id"]
    )
    test_oversized_pids = set(
        test_tta_study[(test_tta_study["shape_h"] > 256) | (test_tta_study["shape_w"] > 256)][
            "patient_id"
        ]
    )
    oversized_recs = [r for r in records if r.patient_id in dev_oversized_pids]
    print(
        f"Running FOV normalization on {len(oversized_recs)} dev oversized patients + test..."
    )
    ov_raw_seg, ov_raw_study, _, _ = _run_cohort(
        oversized_recs, bundle, mode="baseline", fov_normalize=False
    )
    ov_fov_seg, ov_fov_study, _, _ = _run_cohort(
        oversized_recs, bundle, mode="baseline", fov_normalize=True
    )
    test_fov_seg, test_fov_study, _, _ = _run_cohort(
        test_records, bundle, mode="baseline", fov_normalize=True, calibrator=calibrator
    )
    ov_raw_seg.to_csv(out_root / "ablation_oversized_raw_seg.csv", index=False)
    ov_fov_seg.to_csv(out_root / "ablation_oversized_fov_seg.csv", index=False)
    test_fov_seg.to_csv(out_root / "test_fov_norm_seg.csv", index=False)
    test_fov_study.to_csv(out_root / "test_fov_norm_study.csv", index=False)

    ov_raw_all = pd.concat(
        [ov_raw_seg, test_base_seg[test_base_seg["patient_id"].isin(test_oversized_pids)]],
        ignore_index=True,
    )
    ov_fov_all = pd.concat(
        [ov_fov_seg, test_fov_seg[test_fov_seg["patient_id"].isin(test_oversized_pids)]],
        ignore_index=True,
    )
    ov_per_patient = pd.DataFrame(
        {
            "raw_dice": ov_raw_all.groupby("patient_id")["dice"].mean(),
            "fov_dice": ov_fov_all.groupby("patient_id")["dice"].mean(),
        }
    ).reset_index()
    ov_per_patient["delta"] = ov_per_patient["fov_dice"] - ov_per_patient["raw_dice"]
    ov_per_patient.to_csv(gen_dir / "ablation_oversized_per_patient.csv", index=False)

    # Ablation B: QC feature subsets on locked test
    dev_y = dev_study["is_fail"].to_numpy(dtype=np.int32)
    unc_scores = _fit_subset_and_score(dev_feats, dev_y, test_feats, UNCERTAINTY_FEATURES)
    anat_scores = _fit_subset_and_score(dev_feats, dev_y, test_feats, ANATOMY_MASS_FEATURES)

    score_map = {
        "calibrated_ma_qc": test_tta_study["ma_qc_risk_score"].to_numpy(),
        "rule_ma_qc": test_tta_study["rule_ma_qc_risk_score"].to_numpy(),
        "anatomy_mass_only": anat_scores,
        "uncertainty_only": unc_scores,
        "confidence_baseline": test_tta_study["confidence_risk_score"].to_numpy(),
    }
    qc_comp = evaluate_qc_methods(
        test_tta_study["is_fail"].to_numpy(),
        test_tta_study["lv_ef_abs_err"].to_numpy(),
        test_tta_study["min_structure_dice"].to_numpy(),
        score_map,
    )
    export_summary_csv(qc_comp, gen_dir / "qc_comparison.csv")

    rc_rows = compute_risk_coverage_curve(
        test_tta_study["pred_lv_ef_pct"].to_numpy(),
        test_tta_study["gt_lv_ef_pct"].to_numpy(),
        test_tta_study["min_structure_dice"].to_numpy(),
        {
            "calibrated_ma_qc": score_map["calibrated_ma_qc"],
            "rule_ma_qc": score_map["rule_ma_qc"],
            "confidence_baseline": score_map["confidence_baseline"],
        },
    )
    rc_df = pd.DataFrame(rc_rows)
    rc_df.to_csv(gen_dir / "risk_coverage.csv", index=False)

    # Clinical summary tables
    clin_base = _summarize_clinical(test_base_study)
    clin_tta = _summarize_clinical(test_tta_study)
    pass_df = test_tta_study[test_tta_study["qc_status"] == "PASS"]
    clin_pass = _summarize_clinical(pass_df) if len(pass_df) >= 2 else []
    export_summary_csv(clin_base, gen_dir / "clinical_test_baseline.csv")
    export_summary_csv(clin_tta, gen_dir / "clinical_test_tta4.csv")
    if clin_pass:
        export_summary_csv(clin_pass, gen_dir / "clinical_test_maqc_pass.csv")

    # Segmentation summary table (by phase & structure) with bootstrap 95% CIs
    seg_summary = []
    for ph in ("ED", "ES"):
        for st in ("lv_pool", "myocardium", "rv_pool"):
            sub = test_tta_seg[(test_tta_seg["phase"] == ph) & (test_tta_seg["structure"] == st)]
            d_pt, d_lo, d_hi = bootstrap_metric_ci(sub["dice"].to_numpy(), np.mean)
            h_pt, h_lo, h_hi = bootstrap_metric_ci(sub["hd95_mm"].to_numpy(), np.nanmean)
            s_pt, _, _ = bootstrap_metric_ci(sub["surface_dice_2mm"].to_numpy(), np.mean)
            seg_summary.append(
                {
                    "phase": ph,
                    "structure": st,
                    "n": len(sub),
                    "dice_mean": d_pt,
                    "dice_ci95_lo": d_lo,
                    "dice_ci95_hi": d_hi,
                    "hd95_mean": h_pt,
                    "hd95_ci95_lo": h_lo,
                    "hd95_ci95_hi": h_hi,
                    "surface_dice_2mm": s_pt,
                    "empty_rate": float(sub["empty_pred"].mean()),
                }
            )
    export_summary_csv(seg_summary, gen_dir / "segmentation_test_summary.csv")

    # Figures generated strictly from saved CSVs
    plot_subgroup_dice(test_tta_seg, gen_dir / "fig1_subgroup_dice.png")
    plot_bland_altman(test_tta_study, "qc_status", gen_dir / "fig2_bland_altman.png")
    plot_risk_coverage(rc_df, gen_dir / "fig3_risk_coverage.png")
    worst4 = sorted(fail_cands, key=lambda x: float(x["min_dice"]))[:4]
    render_failure_gallery(worst4, gen_dir / "fig4_failure_gallery.png")
    cols = [
        "patient_id",
        "group",
        "min_structure_dice",
        "lv_ef_abs_err",
        "qc_status",
        "ma_qc_risk_score",
    ]
    test_tta_study.sort_values("min_structure_dice").head(4)[cols].to_csv(
        gen_dir / "failure_cases_worst4.csv", index=False
    )

    summary = {
        "total_runtime_sec": round(time.perf_counter() - t_start, 2),
        "dev_n": len(dev_study),
        "test_n": len(test_tta_study),
        "dev_fail_rate": float(dev_study["is_fail"].mean()),
        "test_fail_rate": float(test_tta_study["is_fail"].mean()),
        "dev_5fold_ma_qc_auroc": cv_auroc,
        "dev_5fold_ma_qc_auprc": cv_auprc,
        "dev_confidence_auroc": dev_conf_auroc,
        "test_qc_comparison": qc_comp,
        "test_qc_status_counts": test_tta_study["qc_status"].value_counts().to_dict(),
        "oversized_raw_mean_dice": float(ov_raw_seg["dice"].mean()),
        "oversized_fov_mean_dice": float(ov_fov_seg["dice"].mean()),
        "oversized_all6_raw_mean_dice": float(ov_raw_all["dice"].mean()),
        "oversized_all6_fov_mean_dice": float(ov_fov_all["dice"].mean()),
        "test_baseline_mean_dice": float(test_base_seg["dice"].mean()),
        "test_tta4_mean_dice": float(test_tta_seg["dice"].mean()),
        "test_fov_norm_mean_dice": float(test_fov_seg["dice"].mean()),
    }
    (gen_dir / "summary_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
