use anyhow::Result;
use cardioquant_rs::acdc::{discover_acdc_patients, load_acdc_phase, remap_canonical_to_acdc, write_manifest_csv};
use cardioquant_rs::evaluation::{
    compute_agreement_stats, compute_roc_auc, compute_volume_segmentation_metrics,
};
use cardioquant_rs::inference::{predict_volume_3d, predict_volume_4d};
use cardioquant_rs::nifti::{load_nifti_3d, load_nifti_4d, load_nifti_mask, save_nifti_mask};
use cardioquant_rs::quality_control::{score_study_qc, CalibratedMaQcModel};
use cardioquant_rs::quantification::{
    compute_cine_4d_measurements, compute_phase_measurements, compute_study_measurements,
    DEFAULT_MYOCARDIAL_DENSITY_G_PER_ML,
};
use cardioquant_rs::server::run_server;
use cardioquant_rs::types::{FovMode, InferenceMode, QualityReport, StudyQuantification};
use cardioquant_rs::unet::MonaiResidualUNet;
use cardioquant_rs::viz::render_study_qa_png;
use clap::{Parser, Subcommand, ValueEnum};
use serde::Serialize;
use std::fs;
use std::path::PathBuf;

#[derive(Clone, Copy, ValueEnum)]
enum CliMode {
    Baseline,
    Tta4,
    Tta8,
}

impl From<CliMode> for InferenceMode {
    fn from(m: CliMode) -> Self {
        match m {
            CliMode::Baseline => InferenceMode::Baseline,
            CliMode::Tta4 => InferenceMode::Tta4,
            CliMode::Tta8 => InferenceMode::Tta8,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum CliFov {
    Off,
    Auto,
    Force,
}

impl From<CliFov> for FovMode {
    fn from(f: CliFov) -> Self {
        match f {
            CliFov::Off => FovMode::Off,
            CliFov::Auto => FovMode::Auto,
            CliFov::Force => FovMode::Force,
        }
    }
}

#[derive(Parser)]
#[command(
    name = "cardioquant",
    version,
    about = "Native Rust cardiac MRI segmentation, 3D/4D quantification, and MA-QC framework (research-use only)."
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Build a patient-level ACDC manifest CSV with zero split leakage.
    Manifest {
        #[arg(long, default_value = "ACDC database")]
        dataset_root: PathBuf,
        #[arg(long, default_value = "outputs/acdc_manifest.csv")]
        output: PathBuf,
    },
    /// Segment a single 3D short-axis NIfTI volume and save a geometry-matched mask.
    Infer {
        #[arg(long)]
        image: PathBuf,
        #[arg(long)]
        output_mask: PathBuf,
        #[arg(long, default_value = "study_001")]
        patient_id: String,
        #[arg(long, default_value = "ED")]
        phase: String,
        #[arg(long, value_enum, default_value = "tta4")]
        mode: CliMode,
        #[arg(long, value_enum, default_value = "auto")]
        fov_normalize: CliFov,
        #[arg(long)]
        clean_topology: bool,
        #[arg(long)]
        acdc_labels: bool,
        #[arg(long, default_value = "artifacts/pretrained")]
        bundle_dir: PathBuf,
    },
    /// Compute physical Simpson's rule volumes, EF, and myocardial mass from masks.
    Quantify {
        #[arg(long)]
        ed_mask: PathBuf,
        #[arg(long)]
        es_mask: Option<PathBuf>,
        #[arg(long, default_value = "study_001")]
        patient_id: String,
        #[arg(long)]
        output_json: Option<PathBuf>,
        #[arg(long, default_value_t = DEFAULT_MYOCARDIAL_DENSITY_G_PER_ML)]
        myo_density: f64,
    },
    /// Run full ED/ES segmentation, quantification, MA-QC, and PNG QA overlay export.
    Report {
        #[arg(long)]
        ed: PathBuf,
        #[arg(long)]
        es: PathBuf,
        #[arg(long, default_value = "outputs/rust_report")]
        output_dir: PathBuf,
        #[arg(long, default_value = "study_001")]
        patient_id: String,
        #[arg(long, value_enum, default_value = "tta4")]
        mode: CliMode,
        #[arg(long, value_enum, default_value = "auto")]
        fov_normalize: CliFov,
        #[arg(long, default_value_t = true)]
        clean_topology: bool,
        #[arg(long, default_value = "artifacts/pretrained")]
        bundle_dir: PathBuf,
        #[arg(long, default_value = "configs/ma_qc_weights.json")]
        calibrator_json: PathBuf,
    },
    /// Run full-cycle 4D cine NIfTI analysis and export V(t) volume curve JSON.
    #[command(name = "report-4d")]
    Report4d {
        #[arg(long)]
        cine_4d: PathBuf,
        #[arg(long, default_value = "outputs/rust_4d_report")]
        output_dir: PathBuf,
        #[arg(long, default_value = "study_4d")]
        patient_id: String,
        #[arg(long, value_enum, default_value = "baseline")]
        mode: CliMode,
        #[arg(long, value_enum, default_value = "auto")]
        fov_normalize: CliFov,
        #[arg(long, default_value_t = true)]
        clean_topology: bool,
        #[arg(long, default_value = "artifacts/pretrained")]
        bundle_dir: PathBuf,
    },
    /// Evaluate segmentation, clinical agreement, and MA-QC on ACDC dev/test splits.
    Evaluate {
        #[arg(long, default_value = "ACDC database")]
        dataset_root: PathBuf,
        #[arg(long, default_value = "test")]
        split: String,
        #[arg(long, value_enum, default_value = "tta4")]
        mode: CliMode,
        #[arg(long, value_enum, default_value = "auto")]
        fov_normalize: CliFov,
        #[arg(long)]
        clean_topology: bool,
        #[arg(long, default_value = "outputs/rust_eval")]
        output_dir: PathBuf,
        #[arg(long, default_value = "artifacts/pretrained")]
        bundle_dir: PathBuf,
        #[arg(long, default_value = "configs/ma_qc_weights.json")]
        calibrator_json: PathBuf,
        #[arg(long)]
        max_patients: Option<usize>,
    },
    /// Launch the native Rust Web UI server.
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        #[arg(long, default_value = "artifacts/pretrained")]
        bundle_dir: PathBuf,
        #[arg(long, default_value = "configs/ma_qc_weights.json")]
        calibrator_json: PathBuf,
        #[arg(long, default_value = "ACDC database")]
        dataset_root: PathBuf,
    },
}

#[derive(Serialize)]
struct ReportBundle<'a> {
    disclaimer: &'static str,
    engine: &'static str,
    model_sha256: &'a str,
    inference_mode: InferenceMode,
    fov_normalize_applied: bool,
    topology_cleaned: bool,
    quantification: &'a StudyQuantification,
    quality_control: &'a QualityReport,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Manifest {
            dataset_root,
            output,
        } => {
            let recs = discover_acdc_patients(&dataset_root)?;
            let counts = write_manifest_csv(&recs, &output)?;
            println!("Wrote {} patient records to {}", recs.len(), output.display());
            for ((sp, grp), n) in counts {
                println!("  {sp}/{grp}: {n}");
            }
        }
        Commands::Infer {
            image,
            output_mask,
            patient_id,
            phase,
            mode,
            fov_normalize,
            clean_topology,
            acdc_labels,
            bundle_dir,
        } => {
            let vol = load_nifti_3d(&image)?;
            let net = MonaiResidualUNet::load_from_bundle_dir(&bundle_dir, true)?;
            let out = predict_volume_3d(
                &vol,
                &net,
                &patient_id,
                &phase,
                mode.into(),
                fov_normalize.into(),
                clean_topology,
            );
            let mask_out = if acdc_labels {
                remap_canonical_to_acdc(&out.mask)
            } else {
                out.mask.clone()
            };
            save_nifti_mask(&mask_out, &vol.meta, &output_mask)?;
            println!(
                "Saved {} | fov_norm={} | tta_dis={:.4} | runtime={:.3}s",
                output_mask.display(),
                out.fov_normalized_applied,
                out.tta_disagreement,
                out.runtime_sec
            );
        }
        Commands::Quantify {
            ed_mask,
            es_mask,
            patient_id,
            output_json,
            myo_density,
        } => {
            let (ed_m, ed_meta) = load_nifti_mask(&ed_mask)?;
            let json_text = if let Some(es_p) = es_mask {
                let (es_m, es_meta) = load_nifti_mask(&es_p)?;
                let q = compute_study_measurements(
                    &ed_m,
                    &es_m,
                    ed_meta.spacing_mm,
                    es_meta.spacing_mm,
                    &patient_id,
                    "CUSTOM",
                    "custom",
                    myo_density,
                )?;
                serde_json::to_string_pretty(&q)?
            } else {
                let q = compute_phase_measurements(
                    &ed_m,
                    ed_meta.spacing_mm,
                    &patient_id,
                    "ED",
                    myo_density,
                )?;
                serde_json::to_string_pretty(&q)?
            };
            if let Some(out) = output_json {
                if let Some(p) = out.parent() {
                    fs::create_dir_all(p)?;
                }
                fs::write(&out, &json_text)?;
                println!("Wrote quantification JSON to {}", out.display());
            } else {
                println!("{json_text}");
            }
        }
        Commands::Report {
            ed,
            es,
            output_dir,
            patient_id,
            mode,
            fov_normalize,
            clean_topology,
            bundle_dir,
            calibrator_json,
        } => {
            let ed_vol = load_nifti_3d(&ed)?;
            let es_vol = load_nifti_3d(&es)?;
            let net = MonaiResidualUNet::load_from_bundle_dir(&bundle_dir, true)?;
            let inf_mode: InferenceMode = mode.into();
            let fov_mode: FovMode = fov_normalize.into();

            let ed_out = predict_volume_3d(&ed_vol, &net, &patient_id, "ED", inf_mode, fov_mode, clean_topology);
            let es_out = predict_volume_3d(&es_vol, &net, &patient_id, "ES", inf_mode, fov_mode, clean_topology);

            let quant = compute_study_measurements(
                &ed_out.mask,
                &es_out.mask,
                ed_vol.meta.spacing_mm,
                es_vol.meta.spacing_mm,
                &patient_id,
                "CUSTOM",
                "custom",
                DEFAULT_MYOCARDIAL_DENSITY_G_PER_ML,
            )?;
            let cal = if calibrator_json.is_file() {
                Some(CalibratedMaQcModel::from_json(&calibrator_json)?)
            } else {
                None
            };
            let qc = score_study_qc(&ed_out, &es_out, &quant, cal.as_ref());

            fs::create_dir_all(&output_dir)?;
            save_nifti_mask(&ed_out.mask, &ed_vol.meta, &output_dir.join(format!("{patient_id}_ed_mask.nii.gz")))?;
            save_nifti_mask(&es_out.mask, &es_vol.meta, &output_dir.join(format!("{patient_id}_es_mask.nii.gz")))?;
            render_study_qa_png(
                &ed_vol,
                &es_vol,
                &ed_out,
                &es_out,
                &qc,
                &output_dir.join(format!("{patient_id}_qa_overlay.png")),
            )?;
            let report_path = output_dir.join(format!("{patient_id}_report.json"));
            let bundle = ReportBundle {
                disclaimer: "Research-use only. Not a certified medical device.",
                engine: "cardioquant-rs v0.2.0",
                model_sha256: &net.model_sha256,
                inference_mode: inf_mode,
                fov_normalize_applied: ed_out.fov_normalized_applied || es_out.fov_normalized_applied,
                topology_cleaned: clean_topology,
                quantification: &quant,
                quality_control: &qc,
            };
            fs::write(&report_path, serde_json::to_string_pretty(&bundle)?)?;
            println!(
                "{} | LVEF={:.1}% | EDV={:.1}mL | ESV={:.1}mL | QC={:?} (risk={:.3}) | {}",
                patient_id,
                quant.lv_ef_pct,
                quant.ed.lv_volume_ml,
                quant.es.lv_volume_ml,
                qc.status,
                qc.ma_qc_risk_score,
                report_path.display()
            );
        }
        Commands::Report4d {
            cine_4d,
            output_dir,
            patient_id,
            mode,
            fov_normalize,
            clean_topology,
            bundle_dir,
        } => {
            let vol4d = load_nifti_4d(&cine_4d)?;
            let net = MonaiResidualUNet::load_from_bundle_dir(&bundle_dir, true)?;
            let outs = predict_volume_4d(
                &vol4d,
                &net,
                &patient_id,
                mode.into(),
                fov_normalize.into(),
                clean_topology,
            );
            let cine_q = compute_cine_4d_measurements(&outs, &patient_id, DEFAULT_MYOCARDIAL_DENSITY_G_PER_ML)?;
            fs::create_dir_all(&output_dir)?;
            let out_json = output_dir.join(format!("{patient_id}_4d_report.json"));
            fs::write(&out_json, serde_json::to_string_pretty(&cine_q)?)?;
            println!(
                "{} (4D {} frames) | Auto ED=F{} ES=F{} | LVEF={:.1}% | LVM CV={:.2}% | {}",
                patient_id,
                cine_q.num_frames,
                cine_q.ed_frame_auto,
                cine_q.es_frame_auto,
                cine_q.lv_ef_pct,
                cine_q.myo_mass_cv_pct,
                out_json.display()
            );
        }
        Commands::Evaluate {
            dataset_root,
            split,
            mode,
            fov_normalize,
            clean_topology,
            output_dir,
            bundle_dir,
            calibrator_json,
            max_patients,
        } => {
            let mut recs = discover_acdc_patients(&dataset_root)?;
            if split != "all" {
                recs.retain(|r| r.split == split);
            }
            if let Some(cap) = max_patients {
                recs.truncate(cap);
            }
            let net = MonaiResidualUNet::load_from_bundle_dir(&bundle_dir, true)?;
            let cal = if calibrator_json.is_file() {
                Some(CalibratedMaQcModel::from_json(&calibrator_json)?)
            } else {
                None
            };
            let inf_mode: InferenceMode = mode.into();
            let fov_mode: FovMode = fov_normalize.into();

            fs::create_dir_all(&output_dir)?;
            let mut seg_csv = String::from(
                "patient_id,group,split,phase,structure,dice,hd95_mm,assd_mm,surface_dice_2mm,empty_pred\n",
            );
            let mut study_csv = String::from(
                "patient_id,group,split,pred_lv_edv_ml,gt_lv_edv_ml,pred_lv_esv_ml,gt_lv_esv_ml,pred_lv_ef_pct,gt_lv_ef_pct,lv_ef_abs_err,min_structure_dice,qc_status,ma_qc_risk_score,rule_ma_qc_risk_score,confidence_risk_score\n",
            );

            let mut pred_efs = Vec::new();
            let mut gt_efs = Vec::new();
            let mut y_fail = Vec::new();
            let mut ma_scores = Vec::new();
            let mut rule_scores = Vec::new();
            let mut conf_scores = Vec::new();
            let mut all_dices = Vec::new();

            for r in &recs {
                let (ed_vol, Some(ed_gt)) = load_acdc_phase(r, "ED")? else { continue };
                let (es_vol, Some(es_gt)) = load_acdc_phase(r, "ES")? else { continue };

                let ed_out = predict_volume_3d(&ed_vol, &net, &r.patient_id, "ED", inf_mode, fov_mode, clean_topology);
                let es_out = predict_volume_3d(&es_vol, &net, &r.patient_id, "ES", inf_mode, fov_mode, clean_topology);

                let pred_q = compute_study_measurements(
                    &ed_out.mask,
                    &es_out.mask,
                    ed_vol.meta.spacing_mm,
                    es_vol.meta.spacing_mm,
                    &r.patient_id,
                    &r.group,
                    &r.split,
                    DEFAULT_MYOCARDIAL_DENSITY_G_PER_ML,
                )?;
                let gt_q = compute_study_measurements(
                    &ed_gt,
                    &es_gt,
                    ed_vol.meta.spacing_mm,
                    es_vol.meta.spacing_mm,
                    &r.patient_id,
                    &r.group,
                    &r.split,
                    DEFAULT_MYOCARDIAL_DENSITY_G_PER_ML,
                )?;
                let qc = score_study_qc(&ed_out, &es_out, &pred_q, cal.as_ref());

                let ed_seg = compute_volume_segmentation_metrics(&ed_out.mask, &ed_gt, ed_vol.meta.spacing_mm, 2.0);
                let es_seg = compute_volume_segmentation_metrics(&es_out.mask, &es_gt, es_vol.meta.spacing_mm, 2.0);

                let mut min_dice = 1.0f64;
                for (ph, rows) in [("ED", &ed_seg), ("ES", &es_seg)] {
                    for m in rows {
                        min_dice = min_dice.min(m.dice);
                        all_dices.push(m.dice);
                        seg_csv.push_str(&format!(
                            "{},{},{},{},{},{:.6},{:.4},{:.4},{:.6},{}\n",
                            r.patient_id, r.group, r.split, ph, m.structure, m.dice, m.hd95_mm, m.assd_mm, m.surface_dice_2mm, m.empty_pred
                        ));
                    }
                }
                let ef_err = (pred_q.lv_ef_pct - gt_q.lv_ef_pct).abs();
                let fail = u8::from(ef_err > 5.0 || min_dice < 0.80);

                pred_efs.push(pred_q.lv_ef_pct);
                gt_efs.push(gt_q.lv_ef_pct);
                y_fail.push(fail);
                ma_scores.push(qc.ma_qc_risk_score);
                rule_scores.push(qc.rule_ma_qc_risk_score);
                conf_scores.push(qc.confidence_risk_score);

                study_csv.push_str(&format!(
                    "{},{},{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.6},{:?},{:.6},{:.6},{:.6}\n",
                    r.patient_id,
                    r.group,
                    r.split,
                    pred_q.ed.lv_volume_ml,
                    gt_q.ed.lv_volume_ml,
                    pred_q.es.lv_volume_ml,
                    gt_q.es.lv_volume_ml,
                    pred_q.lv_ef_pct,
                    gt_q.lv_ef_pct,
                    ef_err,
                    min_dice,
                    qc.status,
                    qc.ma_qc_risk_score,
                    qc.rule_ma_qc_risk_score,
                    qc.confidence_risk_score
                ));
            }

            fs::write(output_dir.join("segmentation_metrics.csv"), seg_csv)?;
            fs::write(output_dir.join("study_metrics.csv"), study_csv)?;

            let ef_stats = compute_agreement_stats(&pred_efs, &gt_efs);
            let mean_dice = all_dices.iter().sum::<f64>() / all_dices.len().max(1) as f64;
            let auroc_cal = compute_roc_auc(&y_fail, &ma_scores);
            let auroc_rule = compute_roc_auc(&y_fail, &rule_scores);
            let auroc_conf = compute_roc_auc(&y_fail, &conf_scores);
            println!(
                "Evaluated {} patients ({}) | Mean Dice={:.4} | LV EF MAE={:.2}% LoA=[{:+.1}, {:+.1}]% | AUROC cal={:.3} rule={:.3} conf={:.3}",
                pred_efs.len(),
                split,
                mean_dice,
                ef_stats.mae,
                ef_stats.loa_lower,
                ef_stats.loa_upper,
                auroc_cal,
                auroc_rule,
                auroc_conf
            );
        }
        Commands::Serve {
            host,
            port,
            bundle_dir,
            calibrator_json,
            dataset_root,
        } => {
            let ds = if dataset_root.is_dir() {
                Some(dataset_root)
            } else {
                None
            };
            run_server(&host, port, bundle_dir, Some(calibrator_json), ds).await?;
        }
    }
    Ok(())
}
