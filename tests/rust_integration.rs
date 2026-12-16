use cardioquant_rs::acdc::{remap_acdc_to_canonical, remap_canonical_to_acdc};
use cardioquant_rs::evaluation::{
    compute_agreement_stats, compute_roc_auc, compute_volume_segmentation_metrics,
};
use cardioquant_rs::inference::{clean_mask_topology, predict_volume_3d};
use cardioquant_rs::nifti::{encode_nifti_mask_gz, load_nifti_3d, read_nifti_bytes};
use cardioquant_rs::quality_control::score_study_qc;
use cardioquant_rs::quantification::{compute_phase_measurements, compute_study_measurements};
use cardioquant_rs::types::{
    FovMode, InferenceMode, InferenceOutput, LabelId, Mask3D, VolumeMetadata,
};
use cardioquant_rs::unet::MonaiResidualUNet;
use std::path::Path;

fn make_concentric_mask(
    shape: [usize; 3],
    lv_r: f32,
    myo_outer_r: f32,
    rv_dx: f32,
    rv_r: f32,
) -> Mask3D {
    let [h, w, s] = shape;
    let cy = h as f32 / 2.0;
    let cx = w as f32 / 2.0;
    let mut data = vec![0u8; h * w * s];

    for k in 1..(s - 1) {
        for j in 0..w {
            for i in 0..h {
                let d_lv = (((i as f32) - cy).powi(2) + ((j as f32) - cx).powi(2)).sqrt();
                let d_rv =
                    (((i as f32) - cy).powi(2) + ((j as f32) - (cx + rv_dx)).powi(2)).sqrt();
                let val = if d_lv <= lv_r {
                    LabelId::LvPool.as_u8()
                } else if d_lv <= myo_outer_r {
                    LabelId::Myocardium.as_u8()
                } else if d_rv <= rv_r {
                    LabelId::RvPool.as_u8()
                } else {
                    0
                };
                data[(k * w + j) * h + i] = val;
            }
        }
    }
    Mask3D { data, shape }
}

fn mock_output(mask: Mask3D, phase: &str, spacing: [f32; 3]) -> InferenceOutput {
    let [h, w, s] = mask.shape;
    let vol = h * w * s;
    let mut probs = vec![0.01f32; 4 * vol];
    for v in 0..vol {
        let lbl = mask.data[v] as usize;
        probs[lbl * vol + v] = 0.97;
    }
    let ent = vec![0.05f32; vol];
    InferenceOutput {
        patient_id: "syn_test".to_string(),
        phase: phase.to_string(),
        raw_mask: mask.clone(),
        mask,
        probabilities: probs,
        entropy_map: ent,
        tta_disagreement: 0.04,
        tta_lv_dice: 0.96,
        tta_myo_dice: 0.95,
        tta_rv_dice: 0.95,
        mode: InferenceMode::Tta4,
        fov_normalized_applied: false,
        topology_cleaned: false,
        meta: VolumeMetadata {
            shape: [h, w, s],
            spacing_mm: spacing,
            affine: [
                [-spacing[0], 0.0, 0.0, 0.0],
                [0.0, -spacing[1], 0.0, 0.0],
                [0.0, 0.0, spacing[2], 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            axis_codes: ["L".to_string(), "P".to_string(), "S".to_string()],
            time_step_sec: 1.0,
            source_path: None,
        },
        runtime_sec: 0.01,
    }
}

#[test]
fn test_acdc_label_remap_roundtrip() {
    let m = Mask3D {
        data: vec![0, 1, 2, 3],
        shape: [2, 2, 1],
    };
    let can = remap_acdc_to_canonical(&m).unwrap();
    assert_eq!(can.data, vec![0, 3, 2, 1]);
    let back = remap_canonical_to_acdc(&can);
    assert_eq!(back.data, m.data);
}

#[test]
fn test_nifti_mask_encode_decode_roundtrip() {
    let m = make_concentric_mask([32, 32, 5], 6.0, 10.0, 12.0, 5.0);
    let meta = VolumeMetadata {
        shape: [32, 32, 5],
        spacing_mm: [1.5, 1.5, 10.0],
        affine: [
            [-1.5, 0.0, 0.0, 0.0],
            [0.0, -1.5, 0.0, 0.0],
            [0.0, 0.0, 10.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        axis_codes: ["L".to_string(), "P".to_string(), "S".to_string()],
        time_step_sec: 1.0,
        source_path: None,
    };
    let gz = encode_nifti_mask_gz(&m, &meta).unwrap();
    let (decoded, dims, dec_meta) = read_nifti_bytes(&gz, None).unwrap();
    assert_eq!(dims, [32, 32, 5, 1]);
    assert_eq!(dec_meta.axis_codes, ["L", "P", "S"]);
    let dec_u8: Vec<u8> = decoded.iter().map(|&v| v as u8).collect();
    assert_eq!(dec_u8, m.data);
}

#[test]
fn test_quantification_and_ma_qc() {
    let spacing = [1.5f32, 1.5, 10.0];
    let ed = make_concentric_mask([64, 64, 6], 11.0, 15.0, 17.0, 9.0);
    let es = make_concentric_mask([64, 64, 6], 7.0, 12.37, 15.0, 6.5);
    let q_ed = compute_phase_measurements(&ed, spacing, "p1", "ED", 1.05).unwrap();
    assert!(q_ed.lv_volume_ml > 25.0);
    let study = compute_study_measurements(&ed, &es, spacing, spacing, "p1", "NOR", "test", 1.05).unwrap();
    assert!(study.lv_ef_pct > 40.0 && study.lv_ef_pct < 75.0);
    assert!(study.myo_mass_rel_diff < 0.05);

    let qc = score_study_qc(
        &mock_output(ed.clone(), "ED", spacing),
        &mock_output(es.clone(), "ES", spacing),
        &study,
        None,
    );
    assert_eq!(format!("{:?}", qc.status), "Pass");

    // Seed slice dropout -> MA-QC must reject
    let mut es_gap = es;
    for j in 0..64 {
        for i in 0..64 {
            es_gap.data[(2 * 64 + j) * 64 + i] = 0;
        }
    }
    let study_gap = compute_study_measurements(&ed, &es_gap, spacing, spacing, "gap", "NOR", "test", 1.05).unwrap();
    let qc_gap = score_study_qc(
        &mock_output(ed, "ED", spacing),
        &mock_output(es_gap, "ES", spacing),
        &study_gap,
        None,
    );
    assert_eq!(format!("{:?}", qc_gap.status), "Reject");
}

#[test]
fn test_topology_cleanup_removes_small_island() {
    let mut m = make_concentric_mask([48, 48, 5], 7.0, 11.0, 13.0, 5.0);
    // Add isolated 2-voxel LV island in corner
    m.data[0] = LabelId::LvPool.as_u8();
    m.data[1] = LabelId::LvPool.as_u8();
    let cleaned = clean_mask_topology(&m);
    assert_eq!(cleaned.data[0], 0);
    assert_eq!(cleaned.data[1], 0);
}

#[test]
fn test_3d_segmentation_and_agreement_metrics() {
    let m = make_concentric_mask([32, 32, 5], 6.0, 10.0, 12.0, 5.0);
    let rows = compute_volume_segmentation_metrics(&m, &m, [1.5, 1.5, 10.0], 2.0);
    assert!(rows.iter().all(|r| (r.dice - 1.0).abs() < 1e-6 && r.hd95_mm == 0.0));

    let st = compute_agreement_stats(&[52.0, 62.0], &[50.0, 60.0]);
    assert!((st.bias - 2.0).abs() < 1e-6);
    assert!((compute_roc_auc(&[0, 0, 1, 1], &[0.1, 0.2, 0.8, 0.9]) - 1.0).abs() < 1e-6);
}

#[test]
fn test_rust_unet_inference_on_synthetic_study() {
    let st_path = Path::new("artifacts/pretrained/ventricular_short_axis_3label/models/model.safetensors");
    if !st_path.is_file() {
        return;
    }
    let net = MonaiResidualUNet::load_from_bundle_dir(Path::new("artifacts/pretrained"), true).unwrap();
    let vol = load_nifti_3d(Path::new("examples/synthetic_study/patient_syn_ed.nii.gz")).unwrap();
    let out = predict_volume_3d(&vol, &net, "syn_01", "ED", InferenceMode::Baseline, FovMode::Off, false);
    let q = compute_phase_measurements(&out.mask, vol.meta.spacing_mm, "syn_01", "ED", 1.05).unwrap();
    assert!(q.lv_volume_ml > 50.0 && q.lv_volume_ml < 180.0);
}
