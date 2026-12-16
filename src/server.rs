use crate::acdc::discover_acdc_patients;
use crate::inference::{predict_volume_3d, predict_volume_4d};
use crate::nifti::{encode_nifti_mask_gz, load_nifti_3d, load_nifti_4d, read_nifti_bytes};
use crate::quality_control::{score_study_qc, CalibratedMaQcModel};
use crate::quantification::{
    compute_cine_4d_measurements, compute_study_measurements, DEFAULT_MYOCARDIAL_DENSITY_G_PER_ML,
};
use crate::types::{
    Cine4DQuantification, FovMode, InferenceMode, QualityReport, StudyQuantification,
    Volume3D, Volume4D, VolumeMetadata,
};
use crate::unet::MonaiResidualUNet;
use anyhow::Result;
use axum::extract::{Multipart, Path as AxumPath, State};
use axum::http::{header, StatusCode};
use axum::response::{Html, IntoResponse, Json, Response};
use axum::routing::{get, post};
use axum::Router;
use serde::Serialize;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

const INDEX_HTML: &str = include_str!("../web/index.html");

type MaskCache = Arc<Mutex<HashMap<String, (Vec<u8>, Vec<u8>)>>>;

#[derive(Clone)]
pub struct AppState {
    pub net: Arc<MonaiResidualUNet>,
    pub calibrator: Option<CalibratedMaQcModel>,
    pub presets: Vec<PresetEntry>,
    pub mask_cache: MaskCache,
}

#[derive(Debug, Clone, Serialize)]
pub struct PresetEntry {
    pub id: String,
    pub label: String,
    pub ed_path: PathBuf,
    pub es_path: PathBuf,
    pub cine_4d_path: Option<PathBuf>,
}

#[derive(Serialize)]
struct ErrorPayload {
    error: String,
}

#[derive(Serialize)]
struct PairResponse {
    kind: &'static str,
    study_token: String,
    shape: [usize; 3],
    ed_img: Vec<u8>,
    es_img: Vec<u8>,
    ed_mask: Vec<u8>,
    es_mask: Vec<u8>,
    es_ent: Vec<u8>,
    quantification: StudyQuantification,
    quality_control: QualityReport,
    runtime_sec: f64,
}

#[derive(Serialize)]
struct FramePayload {
    img: Vec<u8>,
    mask: Vec<u8>,
    ent: Vec<u8>,
}

#[derive(Serialize)]
struct Cine4DResponse {
    kind: &'static str,
    shape: [usize; 3],
    frames: Vec<FramePayload>,
    cine_4d: Cine4DQuantification,
    runtime_sec: f64,
}

fn quantize_u8_image(data: &[f32]) -> Vec<u8> {
    let mut vmin = f32::INFINITY;
    let mut vmax = f32::NEG_INFINITY;
    for &v in data {
        vmin = vmin.min(v);
        vmax = vmax.max(v);
    }
    let inv = 1.0 / (vmax - vmin).max(1e-6);
    data.iter()
        .map(|&v| (((v - vmin) * inv).clamp(0.0, 1.0) * 255.0) as u8)
        .collect()
}

fn quantize_u8_entropy(ent: &[f32]) -> Vec<u8> {
    ent.iter()
        .map(|&e| (e.clamp(0.0, 1.0) * 255.0) as u8)
        .collect()
}

fn parse_mode(s: &str) -> InferenceMode {
    match s {
        "baseline" => InferenceMode::Baseline,
        "tta8" => InferenceMode::Tta8,
        _ => InferenceMode::Tta4,
    }
}

fn parse_fov(s: &str) -> FovMode {
    match s {
        "off" => FovMode::Off,
        "force" => FovMode::Force,
        _ => FovMode::Auto,
    }
}

pub fn discover_presets(dataset_root: Option<&std::path::Path>) -> Vec<PresetEntry> {
    let mut list = Vec::new();
    let syn_ed = PathBuf::from("examples/synthetic_study/patient_syn_ed.nii.gz");
    let syn_es = PathBuf::from("examples/synthetic_study/patient_syn_es.nii.gz");
    if syn_ed.is_file() && syn_es.is_file() {
        list.push(PresetEntry {
            id: "synthetic_study".to_string(),
            label: "Synthetic Phantom (examples/synthetic_study)".to_string(),
            ed_path: syn_ed,
            es_path: syn_es,
            cine_4d_path: None,
        });
    }
    if let Some(root) = dataset_root {
        if let Ok(recs) = discover_acdc_patients(root) {
            for r in recs.into_iter().filter(|x| x.split == "test").take(15) {
                list.push(PresetEntry {
                    id: r.patient_id.clone(),
                    label: format!("ACDC {} ({}, test)", r.patient_id, r.group),
                    ed_path: r.ed_image_path,
                    es_path: r.es_image_path,
                    cine_4d_path: r.cine_4d_path,
                });
            }
        }
    }
    list
}

fn err_resp(msg: String) -> Response {
    (StatusCode::BAD_REQUEST, Json(ErrorPayload { error: msg })).into_response()
}

async fn index() -> Html<&'static str> {
    Html(INDEX_HTML)
}

async fn health() -> Json<serde_json::Value> {
    Json(serde_json::json!({ "status": "ok", "engine": "cardioquant-rs" }))
}

async fn get_presets(State(st): State<AppState>) -> Json<Vec<PresetEntry>> {
    Json(st.presets.clone())
}

async fn analyze_pair(State(st): State<AppState>, mut mp: Multipart) -> Response {
    let mut preset_id = String::new();
    let mut mode_str = "tta4".to_string();
    let mut fov_str = "auto".to_string();
    let mut clean_topo = true;
    let mut ed_bytes: Option<Vec<u8>> = None;
    let mut es_bytes: Option<Vec<u8>> = None;

    while let Ok(Some(field)) = mp.next_field().await {
        let name = field.name().unwrap_or("").to_string();
        if name == "ed_file" {
            if let Ok(b) = field.bytes().await {
                if !b.is_empty() {
                    ed_bytes = Some(b.to_vec());
                }
            }
        } else if name == "es_file" {
            if let Ok(b) = field.bytes().await {
                if !b.is_empty() {
                    es_bytes = Some(b.to_vec());
                }
            }
        } else if let Ok(txt) = field.text().await {
            match name.as_str() {
                "preset_id" => preset_id = txt,
                "mode" => mode_str = txt,
                "fov_mode" => fov_str = txt,
                "clean_topology" => clean_topo = txt == "true",
                _ => {}
            }
        }
    }

    let preset = st
        .presets
        .iter()
        .find(|p| p.id == preset_id)
        .or_else(|| st.presets.first());

    let (ed_vol, es_vol, pid) = match (ed_bytes, es_bytes) {
        (Some(eb), Some(sb)) => {
            let (ed_d, _, ed_m) = match read_nifti_bytes(&eb, None) {
                Ok(v) => v,
                Err(e) => return err_resp(format!("Invalid ED NIfTI: {e}")),
            };
            let (es_d, _, es_m) = match read_nifti_bytes(&sb, None) {
                Ok(v) => v,
                Err(e) => return err_resp(format!("Invalid ES NIfTI: {e}")),
            };
            (
                Volume3D { data: ed_d, meta: ed_m },
                Volume3D { data: es_d, meta: es_m },
                "uploaded_study".to_string(),
            )
        }
        _ => {
            let Some(p) = preset else {
                return err_resp("No preset or uploaded ED/ES files provided.".to_string());
            };
            let Ok(ed_v) = load_nifti_3d(&p.ed_path) else {
                return err_resp("Failed to load preset ED NIfTI.".to_string());
            };
            let Ok(es_v) = load_nifti_3d(&p.es_path) else {
                return err_resp("Failed to load preset ES NIfTI.".to_string());
            };
            (ed_v, es_v, p.id.clone())
        }
    };

    let t0 = Instant::now();
    let mode = parse_mode(&mode_str);
    let fov = parse_fov(&fov_str);
    let ed_out = predict_volume_3d(&ed_vol, &st.net, &pid, "ED", mode, fov, clean_topo);
    let es_out = predict_volume_3d(&es_vol, &st.net, &pid, "ES", mode, fov, clean_topo);

    let quant = match compute_study_measurements(
        &ed_out.mask,
        &es_out.mask,
        ed_vol.meta.spacing_mm,
        es_vol.meta.spacing_mm,
        &pid,
        "INTERACTIVE",
        "custom",
        DEFAULT_MYOCARDIAL_DENSITY_G_PER_ML,
    ) {
        Ok(q) => q,
        Err(e) => return err_resp(format!("Quantification failed: {e}")),
    };
    let qc = score_study_qc(&ed_out, &es_out, &quant, st.calibrator.as_ref());

    let token = format!("{}_{}", pid, t0.elapsed().as_nanos());
    if let (Ok(ed_gz), Ok(es_gz)) = (
        encode_nifti_mask_gz(&ed_out.mask, &ed_vol.meta),
        encode_nifti_mask_gz(&es_out.mask, &es_vol.meta),
    ) {
        if let Ok(mut cache) = st.mask_cache.lock() {
            cache.insert(token.clone(), (ed_gz, es_gz));
        }
    }

    Json(PairResponse {
        kind: "pair",
        study_token: token,
        shape: ed_vol.meta.shape,
        ed_img: quantize_u8_image(&ed_vol.data),
        es_img: quantize_u8_image(&es_vol.data),
        ed_mask: ed_out.mask.data,
        es_mask: es_out.mask.data,
        es_ent: quantize_u8_entropy(&es_out.entropy_map),
        quantification: quant,
        quality_control: qc,
        runtime_sec: t0.elapsed().as_secs_f64(),
    })
    .into_response()
}

async fn analyze_4d(State(st): State<AppState>, mut mp: Multipart) -> Response {
    let mut preset_id = String::new();
    let mut mode_str = "baseline".to_string();
    let mut fov_str = "auto".to_string();
    let mut clean_topo = true;
    let mut cine_bytes: Option<Vec<u8>> = None;

    while let Ok(Some(field)) = mp.next_field().await {
        let name = field.name().unwrap_or("").to_string();
        if name == "cine_file" {
            if let Ok(b) = field.bytes().await {
                if !b.is_empty() {
                    cine_bytes = Some(b.to_vec());
                }
            }
        } else if let Ok(txt) = field.text().await {
            match name.as_str() {
                "preset_id" => preset_id = txt,
                "mode" => mode_str = txt,
                "fov_mode" => fov_str = txt,
                "clean_topology" => clean_topo = txt == "true",
                _ => {}
            }
        }
    }

    let (vol4d, pid) = if let Some(cb) = cine_bytes {
        let (data, dims, meta): (Vec<f32>, [usize; 4], VolumeMetadata) = match read_nifti_bytes(&cb, None) {
            Ok(v) => v,
            Err(e) => return err_resp(format!("Invalid 4D NIfTI: {e}")),
        };
        let f_vox = dims[0] * dims[1] * dims[2];
        let mut frames = Vec::with_capacity(dims[3]);
        for t in 0..dims[3] {
            frames.push(Volume3D {
                data: data[t * f_vox..(t + 1) * f_vox].to_vec(),
                meta: meta.clone(),
            });
        }
        (
            Volume4D {
                frames,
                meta,
                num_frames: dims[3],
            },
            "uploaded_4d".to_string(),
        )
    } else {
        let Some(p) = st.presets.iter().find(|x| x.id == preset_id) else {
            return err_resp("Select an ACDC preset with a 4D volume or upload a 4D .nii.gz.".to_string());
        };
        let Some(ref path4d) = p.cine_4d_path else {
            return err_resp(format!("Preset '{}' has no 4D cine file; upload a 4D .nii.gz or select an ACDC patient.", p.id));
        };
        match load_nifti_4d(path4d) {
            Ok(v) => (v, p.id.clone()),
            Err(e) => return err_resp(format!("Failed to load 4D NIfTI: {e}")),
        }
    };

    let t0 = Instant::now();
    let mode = parse_mode(&mode_str);
    let fov = parse_fov(&fov_str);
    let outs = predict_volume_4d(&vol4d, &st.net, &pid, mode, fov, clean_topo);
    let cine_q = match compute_cine_4d_measurements(&outs, &pid, DEFAULT_MYOCARDIAL_DENSITY_G_PER_ML) {
        Ok(q) => q,
        Err(e) => return err_resp(format!("4D quantification failed: {e}")),
    };

    let frames: Vec<FramePayload> = vol4d
        .frames
        .iter()
        .zip(outs.iter())
        .map(|(f, o)| FramePayload {
            img: quantize_u8_image(&f.data),
            mask: o.mask.data.clone(),
            ent: quantize_u8_entropy(&o.entropy_map),
        })
        .collect();

    Json(Cine4DResponse {
        kind: "cine4d",
        shape: vol4d.meta.shape,
        frames,
        cine_4d: cine_q,
        runtime_sec: t0.elapsed().as_secs_f64(),
    })
    .into_response()
}

async fn download_mask(
    State(st): State<AppState>,
    AxumPath((token, kind)): AxumPath<(String, String)>,
) -> Response {
    let cache = st.mask_cache.lock().ok();
    let bytes = cache.and_then(|c| {
        c.get(&token)
            .map(|(ed, es)| if kind == "ed" { ed.clone() } else { es.clone() })
    });
    match bytes {
        Some(gz) => (
            [
                (header::CONTENT_TYPE, "application/gzip".to_string()),
                (
                    header::CONTENT_DISPOSITION,
                    format!("attachment; filename=\"cardioquant_{kind}_mask.nii.gz\""),
                ),
            ],
            gz,
        )
            .into_response(),
        None => (StatusCode::NOT_FOUND, "Mask not found in session cache").into_response(),
    }
}

pub async fn run_server(
    host: &str,
    port: u16,
    bundle_dir: PathBuf,
    calibrator_path: Option<PathBuf>,
    dataset_root: Option<PathBuf>,
) -> Result<()> {
    let net = Arc::new(MonaiResidualUNet::load_from_bundle_dir(&bundle_dir, true)?);
    let calibrator = calibrator_path
        .filter(|p| p.is_file())
        .map(|p| CalibratedMaQcModel::from_json(&p))
        .transpose()?;
    let presets = discover_presets(dataset_root.as_deref());
    let state = AppState {
        net,
        calibrator,
        presets,
        mask_cache: Arc::new(Mutex::new(HashMap::new())),
    };

    let app = Router::new()
        .route("/", get(index))
        .route("/api/health", get(health))
        .route("/api/presets", get(get_presets))
        .route("/api/analyze", post(analyze_pair))
        .route("/api/analyze4d", post(analyze_4d))
        .route("/api/download/{token}/{kind}", get(download_mask))
        .with_state(state);

    let addr = format!("{host}:{port}");
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    println!("CardioQuant-RS Web UI listening at http://{addr}");
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}
