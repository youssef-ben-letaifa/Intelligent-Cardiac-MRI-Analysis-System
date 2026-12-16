use crate::types::{
    Cine4DQuantification, InferenceOutput, LabelId, Mask3D, PhaseQuantification,
    StudyQuantification,
};
use anyhow::{bail, Result};

pub const DEFAULT_MYOCARDIAL_DENSITY_G_PER_ML: f64 = 1.05;

fn voxel_volume_ml(spacing_mm: [f32; 3]) -> Result<f64> {
    if spacing_mm.iter().any(|&s| s <= 0.0 || !s.is_finite()) {
        bail!("Spacing values must be positive, got {:?}", spacing_mm);
    }
    Ok((spacing_mm[0] as f64) * (spacing_mm[1] as f64) * (spacing_mm[2] as f64) / 1000.0)
}

fn active_slices(mask: &Mask3D, label: u8) -> usize {
    let [h, w, s] = mask.shape;
    let slice_len = h * w;
    let mut count = 0usize;
    for k in 0..s {
        let sl = &mask.data[k * slice_len..(k + 1) * slice_len];
        if sl.contains(&label) {
            count += 1;
        }
    }
    count
}

pub fn compute_phase_measurements(
    mask: &Mask3D,
    spacing_mm: [f32; 3],
    patient_id: &str,
    phase: &str,
    myo_density_g_per_ml: f64,
) -> Result<PhaseQuantification> {
    if myo_density_g_per_ml <= 0.0 {
        bail!("Myocardial density must be positive");
    }
    let vox_ml = voxel_volume_ml(spacing_mm)?;
    let mut lv_vox = 0usize;
    let mut myo_vox = 0usize;
    let mut rv_vox = 0usize;
    for &v in &mask.data {
        match v {
            1 => lv_vox += 1,
            2 => myo_vox += 1,
            3 => rv_vox += 1,
            _ => {}
        }
    }
    let myo_vol = myo_vox as f64 * vox_ml;
    Ok(PhaseQuantification {
        patient_id: patient_id.to_string(),
        phase: phase.to_string(),
        lv_volume_ml: lv_vox as f64 * vox_ml,
        rv_volume_ml: rv_vox as f64 * vox_ml,
        myo_volume_ml: myo_vol,
        myo_mass_g: myo_vol * myo_density_g_per_ml,
        myo_density_g_per_ml,
        num_slices: mask.shape[2],
        lv_active_slices: active_slices(mask, LabelId::LvPool.as_u8()),
        rv_active_slices: active_slices(mask, LabelId::RvPool.as_u8()),
        myo_active_slices: active_slices(mask, LabelId::Myocardium.as_u8()),
        slice_thickness_mm: spacing_mm[2] as f64,
        in_plane_spacing_mm: [spacing_mm[0] as f64, spacing_mm[1] as f64],
    })
}

fn ef_pct(edv: f64, esv: f64) -> f64 {
    if edv <= 1e-6 {
        0.0
    } else {
        ((edv - esv) / edv) * 100.0
    }
}

#[allow(clippy::too_many_arguments)]
pub fn compute_study_measurements(
    ed_mask: &Mask3D,
    es_mask: &Mask3D,
    ed_spacing: [f32; 3],
    es_spacing: [f32; 3],
    patient_id: &str,
    group: &str,
    split: &str,
    myo_density_g_per_ml: f64,
) -> Result<StudyQuantification> {
    let ed = compute_phase_measurements(ed_mask, ed_spacing, patient_id, "ED", myo_density_g_per_ml)?;
    let es = compute_phase_measurements(es_mask, es_spacing, patient_id, "ES", myo_density_g_per_ml)?;

    let lv_sv = ed.lv_volume_ml - es.lv_volume_ml;
    let rv_sv = ed.rv_volume_ml - es.rv_volume_ml;
    let lv_ef = ef_pct(ed.lv_volume_ml, es.lv_volume_ml);
    let rv_ef = ef_pct(ed.rv_volume_ml, es.rv_volume_ml);
    let mass_mean = 0.5 * (ed.myo_mass_g + es.myo_mass_g);
    let mass_rel_diff = if mass_mean > 1e-6 {
        (ed.myo_mass_g - es.myo_mass_g).abs() / mass_mean
    } else {
        1.0
    };

    Ok(StudyQuantification {
        patient_id: patient_id.to_string(),
        group: group.to_string(),
        split: split.to_string(),
        ed,
        es,
        lv_sv_ml: lv_sv,
        lv_ef_pct: lv_ef,
        rv_sv_ml: rv_sv,
        rv_ef_pct: rv_ef,
        myo_mass_mean_g: mass_mean,
        myo_mass_rel_diff: mass_rel_diff,
    })
}

pub fn compute_cine_4d_measurements(
    frames: &[InferenceOutput],
    patient_id: &str,
    myo_density_g_per_ml: f64,
) -> Result<Cine4DQuantification> {
    if frames.is_empty() {
        bail!("4D quantification requires at least one frame");
    }
    let mut lv_vols = Vec::with_capacity(frames.len());
    let mut rv_vols = Vec::with_capacity(frames.len());
    let mut myo_masses = Vec::with_capacity(frames.len());
    let mut tta_dis = Vec::with_capacity(frames.len());

    for out in frames {
        let q = compute_phase_measurements(
            &out.mask,
            out.meta.spacing_mm,
            patient_id,
            &out.phase,
            myo_density_g_per_ml,
        )?;
        lv_vols.push(q.lv_volume_ml);
        rv_vols.push(q.rv_volume_ml);
        myo_masses.push(q.myo_mass_g);
        tta_dis.push(out.tta_disagreement as f64);
    }

    let (ed_idx, &lv_edv) = lv_vols
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    let (es_idx, &lv_esv) = lv_vols
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    let rv_edv = rv_vols[ed_idx];
    let rv_esv = rv_vols[es_idx];

    let mass_mean = myo_masses.iter().sum::<f64>() / myo_masses.len() as f64;
    let mass_var = myo_masses
        .iter()
        .map(|m| (m - mass_mean).powi(2))
        .sum::<f64>()
        / myo_masses.len() as f64;
    let mass_cv = if mass_mean > 1e-6 {
        (mass_var.sqrt() / mass_mean) * 100.0
    } else {
        0.0
    };

    let mut per = 0.0f64;
    let mut pfr = 0.0f64;
    for t in 0..lv_vols.len() {
        let next = (t + 1) % lv_vols.len();
        let dv = lv_vols[next] - lv_vols[t];
        if dv < 0.0 && (-dv) > per {
            per = -dv;
        }
        if dv > 0.0 && dv > pfr {
            pfr = dv;
        }
    }

    Ok(Cine4DQuantification {
        patient_id: patient_id.to_string(),
        num_frames: frames.len(),
        ed_frame_auto: ed_idx + 1,
        es_frame_auto: es_idx + 1,
        lv_volumes_ml: lv_vols,
        rv_volumes_ml: rv_vols,
        myo_masses_g: myo_masses,
        tta_disagreements: tta_dis,
        lv_edv_ml: lv_edv,
        lv_esv_ml: lv_esv,
        lv_sv_ml: lv_edv - lv_esv,
        lv_ef_pct: ef_pct(lv_edv, lv_esv),
        rv_edv_ml: rv_edv,
        rv_esv_ml: rv_esv,
        rv_ef_pct: ef_pct(rv_edv, rv_esv),
        myo_mass_mean_g: mass_mean,
        myo_mass_cv_pct: mass_cv,
        peak_ejection_rate_ml_per_frame: per,
        peak_filling_rate_ml_per_frame: pfr,
    })
}
