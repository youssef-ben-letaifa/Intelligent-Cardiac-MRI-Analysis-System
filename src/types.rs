use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum LabelId {
    Background = 0,
    LvPool = 1,
    Myocardium = 2,
    RvPool = 3,
}

impl LabelId {
    pub const FOREGROUND: [LabelId; 3] = [LabelId::LvPool, LabelId::Myocardium, LabelId::RvPool];

    pub fn as_u8(self) -> u8 {
        self as u8
    }

    pub fn name(self) -> &'static str {
        match self {
            LabelId::Background => "background",
            LabelId::LvPool => "lv_pool",
            LabelId::Myocardium => "myocardium",
            LabelId::RvPool => "rv_pool",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum InferenceMode {
    Baseline,
    Tta4,
    Tta8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FovMode {
    Off,
    Auto,
    Force,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VolumeMetadata {
    pub shape: [usize; 3],
    pub spacing_mm: [f32; 3],
    pub affine: [[f32; 4]; 4],
    pub axis_codes: [String; 3],
    pub time_step_sec: f32,
    pub source_path: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct Volume3D {
    pub data: Vec<f32>, // layout: z * (h * w) + y * w + x  (row-major per slice, or wait: keep (x, y, z) consistent!)
    pub meta: VolumeMetadata,
}

impl Volume3D {
    /// Index helper using canonical NIfTI memory layout: [x, y, z] -> x + y * h + z * h * w
    /// where shape = [H (axis 0), W (axis 1), S (axis 2)].
    #[inline]
    pub fn idx(&self, i: usize, j: usize, k: usize) -> usize {
        let [h, w, _] = self.meta.shape;
        (k * w + j) * h + i
    }

    #[inline]
    pub fn voxel_count(&self) -> usize {
        self.meta.shape[0] * self.meta.shape[1] * self.meta.shape[2]
    }
}

#[derive(Debug, Clone)]
pub struct Volume4D {
    pub frames: Vec<Volume3D>,
    pub meta: VolumeMetadata,
    pub num_frames: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Mask3D {
    pub data: Vec<u8>, // layout: (k * w + j) * h + i matching Volume3D
    pub shape: [usize; 3],
}

impl Mask3D {
    #[inline]
    pub fn idx(&self, i: usize, j: usize, k: usize) -> usize {
        let [h, w, _] = self.shape;
        (k * w + j) * h + i
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferenceOutput {
    pub patient_id: String,
    pub phase: String,
    pub mask: Mask3D,
    pub raw_mask: Mask3D,
    /// Shape: 4 * H * W * S flattened as [c * vol + (k * w + j) * h + i]
    pub probabilities: Vec<f32>,
    /// Per-voxel normalized Shannon entropy in [0, 1], same spatial layout as Mask3D
    pub entropy_map: Vec<f32>,
    pub tta_disagreement: f32,
    pub tta_lv_dice: f32,
    pub tta_myo_dice: f32,
    pub tta_rv_dice: f32,
    pub mode: InferenceMode,
    pub fov_normalized_applied: bool,
    pub topology_cleaned: bool,
    pub meta: VolumeMetadata,
    pub runtime_sec: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhaseQuantification {
    pub patient_id: String,
    pub phase: String,
    pub lv_volume_ml: f64,
    pub rv_volume_ml: f64,
    pub myo_volume_ml: f64,
    pub myo_mass_g: f64,
    pub myo_density_g_per_ml: f64,
    pub num_slices: usize,
    pub lv_active_slices: usize,
    pub rv_active_slices: usize,
    pub myo_active_slices: usize,
    pub slice_thickness_mm: f64,
    pub in_plane_spacing_mm: [f64; 2],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StudyQuantification {
    pub patient_id: String,
    pub group: String,
    pub split: String,
    pub ed: PhaseQuantification,
    pub es: PhaseQuantification,
    pub lv_sv_ml: f64,
    pub lv_ef_pct: f64,
    pub rv_sv_ml: f64,
    pub rv_ef_pct: f64,
    pub myo_mass_mean_g: f64,
    pub myo_mass_rel_diff: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Cine4DQuantification {
    pub patient_id: String,
    pub num_frames: usize,
    pub ed_frame_auto: usize,
    pub es_frame_auto: usize,
    pub lv_volumes_ml: Vec<f64>,
    pub rv_volumes_ml: Vec<f64>,
    pub myo_masses_g: Vec<f64>,
    pub tta_disagreements: Vec<f64>,
    pub lv_edv_ml: f64,
    pub lv_esv_ml: f64,
    pub lv_sv_ml: f64,
    pub lv_ef_pct: f64,
    pub rv_edv_ml: f64,
    pub rv_esv_ml: f64,
    pub rv_ef_pct: f64,
    pub myo_mass_mean_g: f64,
    pub myo_mass_cv_pct: f64,
    pub peak_ejection_rate_ml_per_frame: f64,
    pub peak_filling_rate_ml_per_frame: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum QualityStatus {
    Pass,
    Review,
    Reject,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QualityCheckItem {
    pub name: String,
    pub value: f64,
    pub threshold: String,
    pub passed: bool,
    pub severity: String,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QcFeatures {
    pub min_struct_voxels: f64,
    pub total_extra_components: f64,
    pub max_fragment_fraction: f64,
    pub mean_fragment_fraction: f64,
    pub internal_slice_gaps: f64,
    pub max_slice_area_jump: f64,
    pub min_lv_myo_contact: f64,
    pub myo_mass_rel_diff: f64,
    pub lv_ef_pct: f64,
    pub rv_ef_pct: f64,
    pub lv_ef_invalid: f64,
    pub rv_ef_invalid: f64,
    pub mean_fg_entropy: f64,
    pub max_fg_entropy: f64,
    pub mean_margin_uncertainty: f64,
    pub confidence_risk_score: f64,
    pub tta_disagreement_mean: f64,
    pub tta_disagreement_max: f64,
    pub tta_rv_es_disagreement: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QualityReport {
    pub patient_id: String,
    pub status: QualityStatus,
    pub ma_qc_risk_score: f64,
    pub rule_ma_qc_risk_score: f64,
    pub confidence_risk_score: f64,
    pub reasons: Vec<String>,
    pub features: QcFeatures,
    pub checks: Vec<QualityCheckItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PatientStudyRecord {
    pub patient_id: String,
    pub split: String,
    pub group: String,
    pub ed_frame: usize,
    pub es_frame: usize,
    pub nb_frames: usize,
    pub height_cm: Option<f64>,
    pub weight_kg: Option<f64>,
    pub ed_image_path: PathBuf,
    pub ed_gt_path: Option<PathBuf>,
    pub es_image_path: PathBuf,
    pub es_gt_path: Option<PathBuf>,
    pub cine_4d_path: Option<PathBuf>,
}
