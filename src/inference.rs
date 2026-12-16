use crate::preprocess::{
    fov_normalize_scaled, invert_probs_from_fov, scale_intensity_minmax, should_apply_fov_norm,
};
use crate::types::{
    FovMode, InferenceMode, InferenceOutput, LabelId, Mask3D, Volume3D, Volume4D,
};
use crate::unet::MonaiResidualUNet;
use rayon::prelude::*;
use std::collections::VecDeque;
use std::time::Instant;

fn softmax_4ch(logits: &[f32], vol: usize) -> Vec<f32> {
    let mut probs = vec![0.0f32; 4 * vol];
    for v in 0..vol {
        let l0 = logits[v];
        let l1 = logits[vol + v];
        let l2 = logits[2 * vol + v];
        let l3 = logits[3 * vol + v];
        let mx = l0.max(l1).max(l2).max(l3);
        let e0 = (l0 - mx).exp();
        let e1 = (l1 - mx).exp();
        let e2 = (l2 - mx).exp();
        let e3 = (l3 - mx).exp();
        let inv = 1.0 / (e0 + e1 + e2 + e3).max(1e-8);
        probs[v] = e0 * inv;
        probs[vol + v] = e1 * inv;
        probs[2 * vol + v] = e2 * inv;
        probs[3 * vol + v] = e3 * inv;
    }
    probs
}

fn argmax_mask(probs: &[f32], shape: [usize; 3]) -> Mask3D {
    let vol = shape[0] * shape[1] * shape[2];
    let mut data = vec![0u8; vol];
    for v in 0..vol {
        let mut best_c = 0u8;
        let mut best_p = probs[v];
        for c in 1..4usize {
            let p = probs[c * vol + v];
            if p > best_p {
                best_p = p;
                best_c = c as u8;
            }
        }
        data[v] = best_c;
    }
    Mask3D { data, shape }
}

fn entropy_map(probs: &[f32], vol: usize) -> Vec<f32> {
    let inv_ln4 = 1.0 / 4.0f32.ln();
    let mut ent = vec![0.0f32; vol];
    for v in 0..vol {
        let mut sum = 0.0f32;
        for c in 0..4usize {
            let p = probs[c * vol + v].clamp(1e-7, 1.0);
            sum -= p * p.ln();
        }
        ent[v] = sum * inv_ln4;
    }
    ent
}

/// D4 dihedral transforms on NIfTI 3D volume `[k * (h * w) + j * h + i]`.
/// Returns `(transformed_data, transformed_shape)`.
fn d4_forward_vol(data: &[f32], shape: [usize; 3], op: usize) -> (Vec<f32>, [usize; 3]) {
    let [h, w, s] = shape;
    if op == 0 {
        return (data.to_vec(), shape);
    }
    let out_shape = if op >= 4 { [w, h, s] } else { [h, w, s] };
    let [oh, ow, _] = out_shape;
    let mut out = vec![0.0f32; data.len()];

    for k in 0..s {
        for j in 0..w {
            for i in 0..h {
                let (ni, nj) = match op {
                    1 => (h - 1 - i, j),         // flip_h
                    2 => (i, w - 1 - j),         // flip_v
                    3 => (h - 1 - i, w - 1 - j), // rot180
                    4 => (w - 1 - j, i),         // rot90 (axes 0,1)
                    5 => (j, h - 1 - i),         // rot270
                    6 => (j, i),                 // transpose
                    7 => (w - 1 - j, h - 1 - i), // anti-transpose
                    _ => (i, j),
                };
                out[(k * ow + nj) * oh + ni] = data[(k * w + j) * h + i];
            }
        }
    }
    (out, out_shape)
}

fn d4_inverse_probs(probs: &[f32], cur_shape: [usize; 3], orig_shape: [usize; 3], op: usize) -> Vec<f32> {
    if op == 0 {
        return probs.to_vec();
    }
    let [ch, cw, s] = cur_shape;
    let [oh, ow, _] = orig_shape;
    let vol = oh * ow * s;
    let mut out = vec![0.0f32; 4 * vol];

    for c in 0..4usize {
        let c_off = c * vol;
        for k in 0..s {
            for j in 0..ow {
                for i in 0..oh {
                    let (ni, nj) = match op {
                        1 => (oh - 1 - i, j),
                        2 => (i, ow - 1 - j),
                        3 => (oh - 1 - i, ow - 1 - j),
                        4 => (ow - 1 - j, i),
                        5 => (j, oh - 1 - i),
                        6 => (j, i),
                        7 => (ow - 1 - j, oh - 1 - i),
                        _ => (i, j),
                    };
                    out[c_off + (k * ow + j) * oh + i] = probs[c_off + (k * cw + nj) * ch + ni];
                }
            }
        }
    }
    out
}

fn dice_binary_u8(a: &[u8], b: &[u8], label: u8) -> f32 {
    let mut inter = 0usize;
    let mut ca = 0usize;
    let mut cb = 0usize;
    for (&va, &vb) in a.iter().zip(b.iter()) {
        let ma = va == label;
        let mb = vb == label;
        if ma {
            ca += 1;
        }
        if mb {
            cb += 1;
        }
        if ma && mb {
            inter += 1;
        }
    }
    let denom = ca + cb;
    if denom == 0 {
        1.0
    } else {
        (2.0 * inter as f32) / denom as f32
    }
}

/// Optional topological cleanup: for each foreground structure, remove disconnected 3D
/// 6-connected islands smaller than 15% of total structure volume (always keeping largest).
pub fn clean_mask_topology(raw: &Mask3D) -> Mask3D {
    let [h, w, s] = raw.shape;
    let vol = h * w * s;
    let mut cleaned = vec![0u8; vol];
    let mut visited = vec![false; vol];
    let mut queue = VecDeque::new();

    for &cid in &LabelId::FOREGROUND {
        let lbl = cid.as_u8();
        visited.fill(false);
        let mut components: Vec<Vec<usize>> = Vec::new();
        let mut total_vox = 0usize;

        for k in 0..s {
            for j in 0..w {
                for i in 0..h {
                    let start = (k * w + j) * h + i;
                    if raw.data[start] != lbl || visited[start] {
                        continue;
                    }
                    visited[start] = true;
                    queue.clear();
                    queue.push_back((i, j, k));
                    let mut comp = Vec::new();
                    while let Some((ci, cj, ck)) = queue.pop_front() {
                        let idx = (ck * w + cj) * h + ci;
                        comp.push(idx);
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
                            if !visited[nidx] && raw.data[nidx] == lbl {
                                visited[nidx] = true;
                                queue.push_back((ni, nj, nk));
                            }
                        }
                    }
                    total_vox += comp.len();
                    components.push(comp);
                }
            }
        }

        if components.is_empty() {
            continue;
        }
        let max_len = components.iter().map(|c| c.len()).max().unwrap_or(0);
        let min_keep = ((total_vox as f64) * 0.15).ceil() as usize;
        for comp in components {
            if comp.len() == max_len || comp.len() >= min_keep {
                for idx in comp {
                    cleaned[idx] = lbl;
                }
            }
        }
    }

    Mask3D {
        data: cleaned,
        shape: raw.shape,
    }
}

pub fn predict_volume_3d(
    vol: &Volume3D,
    net: &MonaiResidualUNet,
    patient_id: &str,
    phase: &str,
    mode: InferenceMode,
    fov_mode: FovMode,
    clean_topology: bool,
) -> InferenceOutput {
    let t0 = Instant::now();
    let scaled = scale_intensity_minmax(&vol.data);
    let apply_fov = should_apply_fov_norm(fov_mode, vol);

    let (work_data, work_shape, fov_state) = if apply_fov {
        let (norm, st) = fov_normalize_scaled(&scaled, vol.meta.shape, vol.meta.spacing_mm, 1.5, 256);
        (norm, [256, 256, vol.meta.shape[2]], Some(st))
    } else {
        (scaled, vol.meta.shape, None)
    };

    let view_ops: Vec<usize> = match mode {
        InferenceMode::Baseline => vec![0],
        InferenceMode::Tta4 => vec![0, 1, 2, 4], // identity, flip_h, flip_v, rot90
        InferenceMode::Tta8 => vec![0, 1, 2, 3, 4, 5, 6, 7], // full D4 dihedral group
    };

    let orig_vol = vol.voxel_count();
    let work_vol = work_shape[0] * work_shape[1] * work_shape[2];

    let view_probs: Vec<Vec<f32>> = view_ops
        .par_iter()
        .map(|&op| {
            let (aug_vol, aug_shape) = d4_forward_vol(&work_data, work_shape, op);
            let logits = net.infer_volume_logits(&aug_vol, aug_shape);
            let probs_aug = softmax_4ch(&logits, work_vol);
            let probs_work = d4_inverse_probs(&probs_aug, aug_shape, work_shape, op);
            match &fov_state {
                Some(st) => invert_probs_from_fov(&probs_work, st),
                None => probs_work,
            }
        })
        .collect();

    let mut mean_probs = vec![0.0f32; 4 * orig_vol];
    let inv_n = 1.0 / view_probs.len() as f32;
    for vp in &view_probs {
        for (dst, &src) in mean_probs.iter_mut().zip(vp.iter()) {
            *dst += src * inv_n;
        }
    }

    let raw_mask = argmax_mask(&mean_probs, vol.meta.shape);
    let ent = entropy_map(&mean_probs, orig_vol);

    let (tta_lv, tta_myo, tta_rv, tta_dis) = if view_probs.len() > 1 {
        let view_masks: Vec<Mask3D> = view_probs
            .iter()
            .map(|vp| argmax_mask(vp, vol.meta.shape))
            .collect();
        let mean_for = |cid: LabelId| -> f32 {
            let lbl = cid.as_u8();
            let sum: f32 = view_masks
                .iter()
                .map(|vm| dice_binary_u8(&vm.data, &raw_mask.data, lbl))
                .sum();
            sum / view_masks.len() as f32
        };
        let lv = mean_for(LabelId::LvPool);
        let myo = mean_for(LabelId::Myocardium);
        let rv = mean_for(LabelId::RvPool);
        (lv, myo, rv, 1.0 - (lv + myo + rv) / 3.0)
    } else {
        (1.0, 1.0, 1.0, 0.0)
    };

    let final_mask = if clean_topology {
        clean_mask_topology(&raw_mask)
    } else {
        raw_mask.clone()
    };

    InferenceOutput {
        patient_id: patient_id.to_string(),
        phase: phase.to_string(),
        mask: final_mask,
        raw_mask,
        probabilities: mean_probs,
        entropy_map: ent,
        tta_disagreement: tta_dis,
        tta_lv_dice: tta_lv,
        tta_myo_dice: tta_myo,
        tta_rv_dice: tta_rv,
        mode,
        fov_normalized_applied: apply_fov,
        topology_cleaned: clean_topology,
        meta: vol.meta.clone(),
        runtime_sec: t0.elapsed().as_secs_f64(),
    }
}

pub fn predict_volume_4d(
    vol4d: &Volume4D,
    net: &MonaiResidualUNet,
    patient_id: &str,
    mode: InferenceMode,
    fov_mode: FovMode,
    clean_topology: bool,
) -> Vec<InferenceOutput> {
    vol4d
        .frames
        .par_iter()
        .enumerate()
        .map(|(t, frame)| {
            predict_volume_3d(
                frame,
                net,
                patient_id,
                &format!("T{:02}", t + 1),
                mode,
                fov_mode,
                clean_topology,
            )
        })
        .collect()
}
