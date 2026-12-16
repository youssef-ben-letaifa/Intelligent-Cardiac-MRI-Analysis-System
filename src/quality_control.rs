use crate::types::{
    InferenceOutput, LabelId, Mask3D, QcFeatures, QualityCheckItem, QualityReport, QualityStatus,
    StudyQuantification,
};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibratedMaQcModel {
    pub feature_names: Vec<String>,
    pub scaler_mean: Vec<f64>,
    pub scaler_scale: Vec<f64>,
    pub weights: Vec<f64>,
    pub intercept: f64,
    pub review_threshold: f64,
    pub reject_threshold: f64,
}

impl CalibratedMaQcModel {
    pub fn from_json(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)?;
        let model: Self = serde_json::from_str(&text)?;
        Ok(model)
    }

    pub fn predict_risk(&self, f: &QcFeatures) -> f64 {
        let mut z = self.intercept;
        for (idx, name) in self.feature_names.iter().enumerate() {
            let val = feature_by_name(f, name);
            let scale = self.scaler_scale[idx].max(1e-8);
            z += ((val - self.scaler_mean[idx]) / scale) * self.weights[idx];
        }
        sigmoid(z)
    }
}

fn feature_by_name(f: &QcFeatures, name: &str) -> f64 {
    match name {
        "max_fragment_fraction" => f.max_fragment_fraction,
        "internal_slice_gaps" => f.internal_slice_gaps,
        "max_slice_area_jump" => f.max_slice_area_jump,
        "min_lv_myo_contact" => f.min_lv_myo_contact,
        "myo_mass_rel_diff" => f.myo_mass_rel_diff,
        "lv_ef_invalid" => f.lv_ef_invalid,
        "rv_ef_invalid" => f.rv_ef_invalid,
        "max_fg_entropy" => f.max_fg_entropy,
        "mean_margin_uncertainty" => f.mean_margin_uncertainty,
        "tta_disagreement_mean" => f.tta_disagreement_mean,
        "tta_disagreement_max" => f.tta_disagreement_max,
        _ => 0.0,
    }
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x.clamp(-30.0, 30.0)).exp())
}

fn connected_component_stats(mask: &Mask3D, label: u8) -> (usize, f64) {
    let [h, w, s] = mask.shape;
    let vol = h * w * s;
    let mut visited = vec![false; vol];
    let mut total_vox = 0usize;
    let mut num_cc = 0usize;
    let mut max_cc = 0usize;
    let mut queue = VecDeque::new();

    for k in 0..s {
        for j in 0..w {
            for i in 0..h {
                let idx0 = (k * w + j) * h + i;
                if mask.data[idx0] != label || visited[idx0] {
                    continue;
                }
                visited[idx0] = true;
                queue.clear();
                queue.push_back((i, j, k));
                let mut sz = 0usize;
                while let Some((ci, cj, ck)) = queue.pop_front() {
                    sz += 1;
                    let neighbors = [
                        (ci.wrapping_sub(1), cj, ck, ci > 0),
                        (ci + 1, cj, ck, ci + 1 < h),
                        (ci, cj.wrapping_sub(1), ck, cj > 0),
                        (ci, cj + 1, ck, cj + 1 < w),
                        (ci, cj, ck.wrapping_sub(1), ck > 0),
                        (ci, cj, ck + 1, ck + 1 < s),
                    ];
                    for (ni, nj, nk, ok) in neighbors {
                        if !ok {
                            continue;
                        }
                        let nidx = (nk * w + nj) * h + ni;
                        if !visited[nidx] && mask.data[nidx] == label {
                            visited[nidx] = true;
                            queue.push_back((ni, nj, nk));
                        }
                    }
                }
                num_cc += 1;
                total_vox += sz;
                if sz > max_cc {
                    max_cc = sz;
                }
            }
        }
    }

    if total_vox == 0 {
        (0, 1.0)
    } else if num_cc <= 1 {
        (0, 0.0)
    } else {
        (num_cc - 1, (total_vox - max_cc) as f64 / total_vox as f64)
    }
}

fn slice_counts(mask: &Mask3D, label: u8) -> Vec<usize> {
    let [h, w, s] = mask.shape;
    let slice_len = h * w;
    (0..s)
        .map(|k| {
            mask.data[k * slice_len..(k + 1) * slice_len]
                .iter()
                .filter(|&&v| v == label)
                .count()
        })
        .collect()
}

fn internal_slice_gaps(mask: &Mask3D, label: u8) -> usize {
    let counts = slice_counts(mask, label);
    let active: Vec<usize> = counts
        .iter()
        .enumerate()
        .filter_map(|(z, &c)| if c > 0 { Some(z) } else { None })
        .collect();
    if active.len() <= 1 {
        return 0;
    }
    let zmin = active[0];
    let zmax = active[active.len() - 1];
    counts[zmin..=zmax].iter().filter(|&&c| c == 0).count()
}

fn max_interior_area_jump(mask: &Mask3D, label: u8) -> f64 {
    let counts = slice_counts(mask, label);
    let active: Vec<f64> = counts
        .iter()
        .filter_map(|&c| if c > 0 { Some(c as f64) } else { None })
        .collect();
    if active.len() <= 2 {
        return 0.0;
    }
    let interior = &active[1..active.len() - 1];
    if interior.len() <= 1 {
        return 0.0;
    }
    let mut max_r = 0.0f64;
    for w in interior.windows(2) {
        let den = w[0].max(w[1]);
        if den > 0.0 {
            max_r = max_r.max((w[1] - w[0]).abs() / den);
        }
    }
    max_r
}

fn lv_myo_contact_fraction(mask: &Mask3D) -> f64 {
    let [h, w, s] = mask.shape;
    let slice_len = h * w;
    let mut scores = Vec::new();
    let lv_lbl = LabelId::LvPool.as_u8();
    let myo_lbl = LabelId::Myocardium.as_u8();

    for k in 0..s {
        let sl = &mask.data[k * slice_len..(k + 1) * slice_len];
        let lv_cnt = sl.iter().filter(|&&v| v == lv_lbl).count();
        if lv_cnt < 15 {
            continue;
        }
        let mut rim_cnt = 0usize;
        let mut touch_cnt = 0usize;
        for j in 0..w {
            for i in 0..h {
                let idx = j * h + i;
                if sl[idx] == lv_lbl {
                    continue;
                }
                let has_lv_nbr = (i > 0 && sl[j * h + (i - 1)] == lv_lbl)
                    || (i + 1 < h && sl[j * h + (i + 1)] == lv_lbl)
                    || (j > 0 && sl[(j - 1) * h + i] == lv_lbl)
                    || (j + 1 < w && sl[(j + 1) * h + i] == lv_lbl);
                if has_lv_nbr {
                    rim_cnt += 1;
                    if sl[idx] == myo_lbl {
                        touch_cnt += 1;
                    }
                }
            }
        }
        if rim_cnt > 0 {
            scores.push(touch_cnt as f64 / rim_cnt as f64);
        }
    }

    if scores.is_empty() {
        return 0.0;
    }
    scores.sort_by(|a, b| a.total_cmp(b));
    let n = scores.len();
    if n % 2 == 1 {
        scores[n / 2]
    } else {
        0.5 * (scores[n / 2 - 1] + scores[n / 2])
    }
}

fn uncertainty_stats(out: &InferenceOutput) -> (f64, f64, f64) {
    let [h, w, s] = out.raw_mask.shape;
    let slice_len = h * w;
    let vol = slice_len * s;

    let mut ent_sum = 0.0f64;
    let mut margin_sum = 0.0f64;
    let mut conf_sum = 0.0f64;
    let mut count = 0usize;

    for k in 0..s {
        let sl_off = k * slice_len;
        let sl = &out.raw_mask.data[sl_off..sl_off + slice_len];
        if !sl.iter().any(|&v| v > 0) {
            continue;
        }
        for j in 0..w {
            for i in 0..h {
                // 2D L1/Chebyshev distance <= 2 from foreground
                let mut near_fg = false;
                let j0 = j.saturating_sub(2);
                let j1 = (j + 2).min(w - 1);
                let i0 = i.saturating_sub(2);
                let i1 = (i + 2).min(h - 1);
                'nbr: for nj in j0..=j1 {
                    for ni in i0..=i1 {
                        if (ni as isize - i as isize).abs() + (nj as isize - j as isize).abs() <= 2
                            && sl[nj * h + ni] > 0
                        {
                            near_fg = true;
                            break 'nbr;
                        }
                    }
                }
                if !near_fg {
                    continue;
                }
                let idx = sl_off + j * h + i;
                ent_sum += out.entropy_map[idx] as f64;
                let mut p = [
                    out.probabilities[idx],
                    out.probabilities[vol + idx],
                    out.probabilities[2 * vol + idx],
                    out.probabilities[3 * vol + idx],
                ];
                p.sort_by(|a, b| a.total_cmp(b));
                margin_sum += 1.0 - (p[3] - p[2]) as f64;
                conf_sum += 1.0 - p[3] as f64;
                count += 1;
            }
        }
    }

    if count == 0 {
        (1.0, 1.0, 1.0)
    } else {
        let n = count as f64;
        (ent_sum / n, margin_sum / n, conf_sum / n)
    }
}

pub fn extract_qc_features(
    ed_out: &InferenceOutput,
    es_out: &InferenceOutput,
    quant: &StudyQuantification,
) -> QcFeatures {
    let mut extra_cc = 0usize;
    let mut frag_fracs = Vec::with_capacity(6);
    let mut slice_gaps = 0usize;
    let mut max_jump = 0.0f64;
    let mut min_vox = usize::MAX;

    for out in [ed_out, es_out] {
        let m = &out.raw_mask;
        for &cid in &LabelId::FOREGROUND {
            let lbl = cid.as_u8();
            let vox = m.data.iter().filter(|&&v| v == lbl).count();
            min_vox = min_vox.min(vox);
            let (ecc, ff) = connected_component_stats(m, lbl);
            extra_cc += ecc;
            frag_fracs.push(ff);
            slice_gaps += internal_slice_gaps(m, lbl);
            max_jump = max_jump.max(max_interior_area_jump(m, lbl));
        }
    }

    let min_contact =
        lv_myo_contact_fraction(&ed_out.raw_mask).min(lv_myo_contact_fraction(&es_out.raw_mask));

    let (ed_ent, ed_margin, ed_conf) = uncertainty_stats(ed_out);
    let (es_ent, es_margin, es_conf) = uncertainty_stats(es_out);

    let all_tta = [
        ed_out.tta_lv_dice as f64,
        ed_out.tta_myo_dice as f64,
        ed_out.tta_rv_dice as f64,
        es_out.tta_lv_dice as f64,
        es_out.tta_myo_dice as f64,
        es_out.tta_rv_dice as f64,
    ];
    let tta_mean = 1.0 - (all_tta.iter().sum::<f64>() / all_tta.len() as f64);
    let tta_max = 1.0 - all_tta.iter().copied().fold(1.0f64, f64::min);

    QcFeatures {
        min_struct_voxels: if min_vox == usize::MAX { 0.0 } else { min_vox as f64 },
        total_extra_components: extra_cc as f64,
        max_fragment_fraction: frag_fracs.iter().copied().fold(0.0f64, f64::max),
        mean_fragment_fraction: frag_fracs.iter().sum::<f64>() / frag_fracs.len() as f64,
        internal_slice_gaps: slice_gaps as f64,
        max_slice_area_jump: max_jump,
        min_lv_myo_contact: min_contact,
        myo_mass_rel_diff: quant.myo_mass_rel_diff,
        lv_ef_pct: quant.lv_ef_pct,
        rv_ef_pct: quant.rv_ef_pct,
        lv_ef_invalid: if quant.lv_ef_pct <= 0.0 || quant.lv_ef_pct >= 85.0 { 1.0 } else { 0.0 },
        rv_ef_invalid: if quant.rv_ef_pct < -5.0 || quant.rv_ef_pct >= 85.0 { 1.0 } else { 0.0 },
        mean_fg_entropy: 0.5 * (ed_ent + es_ent),
        max_fg_entropy: ed_ent.max(es_ent),
        mean_margin_uncertainty: 0.5 * (ed_margin + es_margin),
        confidence_risk_score: ed_conf.max(es_conf),
        tta_disagreement_mean: tta_mean,
        tta_disagreement_max: tta_max,
        tta_rv_es_disagreement: 1.0 - es_out.tta_rv_dice as f64,
    }
}

pub fn compute_rule_based_risk(f: &QcFeatures) -> f64 {
    if f.min_struct_voxels <= 0.0 {
        return 1.0;
    }
    let z = 1.8 * (f.myo_mass_rel_diff / 0.30).min(1.0)
        + 1.6 * ((0.70 - f.min_lv_myo_contact).max(0.0) / 0.35).min(1.0)
        + 1.6 * (f.tta_disagreement_max / 0.30).min(1.0)
        + 1.2 * (f.max_fragment_fraction / 0.20).min(1.0)
        + 1.0 * (f.internal_slice_gaps / 2.0).min(1.0)
        + 1.0 * (f.max_fg_entropy / 0.25).min(1.0)
        + 1.5 * f.lv_ef_invalid
        + 0.8 * f.rv_ef_invalid
        - 3.0;
    sigmoid(z)
}

pub fn score_study_qc(
    ed_out: &InferenceOutput,
    es_out: &InferenceOutput,
    quant: &StudyQuantification,
    calibrator: Option<&CalibratedMaQcModel>,
) -> QualityReport {
    let f = extract_qc_features(ed_out, es_out, quant);
    let checks = vec![
        QualityCheckItem {
            name: "structure_presence".to_string(),
            value: f.min_struct_voxels,
            threshold: "> 0 voxels".to_string(),
            passed: f.min_struct_voxels > 0.0,
            severity: if f.min_struct_voxels > 0.0 { "info" } else { "fail" }.to_string(),
            detail: if f.min_struct_voxels > 0.0 {
                "All six ED/ES structures non-empty".to_string()
            } else {
                "Empty structure mask detected".to_string()
            },
        },
        QualityCheckItem {
            name: "slice_continuity".to_string(),
            value: f.internal_slice_gaps,
            threshold: "< 1 gaps".to_string(),
            passed: f.internal_slice_gaps < 1.0,
            severity: if f.internal_slice_gaps < 1.0 { "info" } else { "fail" }.to_string(),
            detail: if f.internal_slice_gaps == 0.0 {
                "No interior slice dropout".to_string()
            } else {
                format!("{} interior empty slice gap(s)", f.internal_slice_gaps as usize)
            },
        },
        QualityCheckItem {
            name: "component_coherence".to_string(),
            value: f.max_fragment_fraction,
            threshold: "< 0.05".to_string(),
            passed: f.max_fragment_fraction < 0.05,
            severity: if f.max_fragment_fraction >= 0.15 {
                "fail"
            } else if f.max_fragment_fraction >= 0.05 {
                "warn"
            } else {
                "info"
            }
            .to_string(),
            detail: format!("Max out-of-component voxel fraction={:.3}", f.max_fragment_fraction),
        },
        QualityCheckItem {
            name: "lv_myo_containment".to_string(),
            value: f.min_lv_myo_contact,
            threshold: ">= 0.55".to_string(),
            passed: f.min_lv_myo_contact >= 0.55,
            severity: if f.min_lv_myo_contact >= 0.55 { "info" } else { "fail" }.to_string(),
            detail: format!("Min mid-slice LV-myocardium rim contact={:.3}", f.min_lv_myo_contact),
        },
        QualityCheckItem {
            name: "ed_es_mass_conservation".to_string(),
            value: f.myo_mass_rel_diff,
            threshold: "< 0.15".to_string(),
            passed: f.myo_mass_rel_diff < 0.15,
            severity: if f.myo_mass_rel_diff >= 0.30 {
                "fail"
            } else if f.myo_mass_rel_diff >= 0.15 {
                "warn"
            } else {
                "info"
            }
            .to_string(),
            detail: format!("Relative ED/ES myocardial mass mismatch={:.3}", f.myo_mass_rel_diff),
        },
        QualityCheckItem {
            name: "physiological_ef_bounds".to_string(),
            value: f.lv_ef_pct,
            threshold: "0 < LVEF < 85%, -5 <= RVEF < 85%".to_string(),
            passed: f.lv_ef_invalid == 0.0 && f.rv_ef_invalid == 0.0,
            severity: if f.lv_ef_invalid == 0.0 && f.rv_ef_invalid == 0.0 {
                "info"
            } else {
                "fail"
            }
            .to_string(),
            detail: format!("LVEF={:.1}%, RVEF={:.1}%", f.lv_ef_pct, f.rv_ef_pct),
        },
        QualityCheckItem {
            name: "tta_stability".to_string(),
            value: f.tta_disagreement_max,
            threshold: "< 0.12".to_string(),
            passed: f.tta_disagreement_max < 0.12,
            severity: if f.tta_disagreement_max >= 0.25 {
                "fail"
            } else if f.tta_disagreement_max >= 0.12 {
                "warn"
            } else {
                "info"
            }
            .to_string(),
            detail: format!("Max dihedral TTA disagreement={:.3}", f.tta_disagreement_max),
        },
    ];

    let rule_risk = compute_rule_based_risk(&f);
    let (risk_score, rev_thr, rej_thr) = match calibrator {
        Some(c) => (c.predict_risk(&f), c.review_threshold, c.reject_threshold),
        None => (rule_risk, 0.40, 0.65),
    };

    let fails: Vec<String> = checks
        .iter()
        .filter(|c| c.severity == "fail")
        .map(|c| format!("{}: {}", c.name, c.detail))
        .collect();
    let warns: Vec<String> = checks
        .iter()
        .filter(|c| c.severity == "warn")
        .map(|c| format!("{}: {}", c.name, c.detail))
        .collect();

    let status = if !fails.is_empty() || risk_score >= rej_thr {
        QualityStatus::Reject
    } else if !warns.is_empty() || risk_score >= rev_thr {
        QualityStatus::Review
    } else {
        QualityStatus::Pass
    };

    let mut reasons = fails;
    reasons.extend(warns);
    let conf_risk = f.confidence_risk_score;

    QualityReport {
        patient_id: quant.patient_id.clone(),
        status,
        ma_qc_risk_score: risk_score,
        rule_ma_qc_risk_score: rule_risk,
        confidence_risk_score: conf_risk,
        reasons,
        features: f,
        checks,
    }
}
