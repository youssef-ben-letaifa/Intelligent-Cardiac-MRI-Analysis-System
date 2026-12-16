use crate::types::{FovMode, Volume3D};

pub fn scale_intensity_minmax(data: &[f32]) -> Vec<f32> {
    if data.is_empty() {
        return Vec::new();
    }
    let mut vmin = f32::INFINITY;
    let mut vmax = f32::NEG_INFINITY;
    for &v in data {
        if v < vmin {
            vmin = v;
        }
        if v > vmax {
            vmax = v;
        }
    }
    let denom = vmax - vmin;
    if denom <= 1e-8 {
        return vec![0.0; data.len()];
    }
    data.iter().map(|&v| (v - vmin) / denom).collect()
}

#[derive(Debug, Clone)]
pub struct FovTransformState {
    pub orig_shape: [usize; 3],
    pub resampled_hw: [usize; 2],
    pub canvas_size: usize,
}

pub fn should_apply_fov_norm(mode: FovMode, vol: &Volume3D) -> bool {
    match mode {
        FovMode::Off => false,
        FovMode::Force => true,
        FovMode::Auto => {
            let [h, w, _] = vol.meta.shape;
            let [dx, dy, _] = vol.meta.spacing_mm;
            h > 256 || w > 256 || dx < 1.0 || dy < 1.0
        }
    }
}

fn bilinear_resize_2d(
    src: &[f32], // layout: row-major (j * h + i) or wait: src[i + j * h] -> axis0=h, axis1=w
    h: usize,
    w: usize,
    out_h: usize,
    out_w: usize,
    oob_val: f32,
) -> Vec<f32> {
    let mut out = vec![oob_val; out_h * out_w];
    let scale_i = if out_h > 1 && h > 1 {
        (h - 1) as f32 / (out_h - 1) as f32
    } else {
        0.0
    };
    let scale_j = if out_w > 1 && w > 1 {
        (w - 1) as f32 / (out_w - 1) as f32
    } else {
        0.0
    };

    for nj in 0..out_w {
        let fj = nj as f32 * scale_j;
        let j0 = (fj.floor() as usize).min(w.saturating_sub(1));
        let j1 = (j0 + 1).min(w.saturating_sub(1));
        let dj = fj - j0 as f32;
        for ni in 0..out_h {
            let fi = ni as f32 * scale_i;
            let i0 = (fi.floor() as usize).min(h.saturating_sub(1));
            let i1 = (i0 + 1).min(h.saturating_sub(1));
            let di = fi - i0 as f32;

            let v00 = src[j0 * h + i0];
            let v10 = src[j0 * h + i1];
            let v01 = src[j1 * h + i0];
            let v11 = src[j1 * h + i1];

            let v0 = v00 * (1.0 - di) + v10 * di;
            let v1 = v01 * (1.0 - di) + v11 * di;
            out[nj * out_h + ni] = v0 * (1.0 - dj) + v1 * dj;
        }
    }
    out
}

fn center_pad_or_crop_2d(
    src: &[f32],
    h: usize,
    w: usize,
    target_h: usize,
    target_w: usize,
    fill_val: f32,
) -> Vec<f32> {
    let mut out = vec![fill_val; target_h * target_w];
    let src_i0 = h.saturating_sub(target_h) / 2;
    let src_j0 = w.saturating_sub(target_w) / 2;
    let dst_i0 = target_h.saturating_sub(h) / 2;
    let dst_j0 = target_w.saturating_sub(w) / 2;
    let copy_h = h.min(target_h);
    let copy_w = w.min(target_w);

    for dj in 0..copy_w {
        for di in 0..copy_h {
            out[(dst_j0 + dj) * target_h + (dst_i0 + di)] =
                src[(src_j0 + dj) * h + (src_i0 + di)];
        }
    }
    out
}

pub fn fov_normalize_scaled(
    scaled: &[f32],
    shape: [usize; 3],
    spacing_mm: [f32; 3],
    target_spacing_mm: f32,
    canvas_size: usize,
) -> (Vec<f32>, FovTransformState) {
    let [h, w, s] = shape;
    let [dx, dy, _] = spacing_mm;
    let res_h = ((h as f32 * dx / target_spacing_mm).round() as usize).max(1);
    let res_w = ((w as f32 * dy / target_spacing_mm).round() as usize).max(1);

    let slice_in_len = h * w;
    let slice_out_len = canvas_size * canvas_size;
    let mut out = vec![0.0f32; slice_out_len * s];

    for k in 0..s {
        let sl = &scaled[k * slice_in_len..(k + 1) * slice_in_len];
        let resampled = bilinear_resize_2d(sl, h, w, res_h, res_w, 0.0);
        let fitted = center_pad_or_crop_2d(&resampled, res_h, res_w, canvas_size, canvas_size, 0.0);
        out[k * slice_out_len..(k + 1) * slice_out_len].copy_from_slice(&fitted);
    }

    (
        out,
        FovTransformState {
            orig_shape: shape,
            resampled_hw: [res_h, res_w],
            canvas_size,
        },
    )
}

pub fn invert_probs_from_fov(probs_canvas: &[f32], state: &FovTransformState) -> Vec<f32> {
    let [orig_h, orig_w, s] = state.orig_shape;
    let [res_h, res_w] = state.resampled_hw;
    let c_size = state.canvas_size;
    let canvas_vol = c_size * c_size * s;
    let orig_vol = orig_h * orig_w * s;
    let mut restored = vec![0.0f32; 4 * orig_vol];

    for c in 0..4 {
        let fill = if c == 0 { 1.0 } else { 0.0 };
        for k in 0..s {
            let sl = &probs_canvas[c * canvas_vol + k * c_size * c_size
                ..c * canvas_vol + (k + 1) * c_size * c_size];
            let unpadded = center_pad_or_crop_2d(sl, c_size, c_size, res_h, res_w, fill);
            let native = bilinear_resize_2d(&unpadded, res_h, res_w, orig_h, orig_w, fill);
            let dst_off = c * orig_vol + k * orig_h * orig_w;
            restored[dst_off..dst_off + orig_h * orig_w].copy_from_slice(&native);
        }
    }

    for v in 0..orig_vol {
        let sum = (restored[v]
            + restored[orig_vol + v]
            + restored[2 * orig_vol + v]
            + restored[3 * orig_vol + v])
            .max(1e-8);
        for c in 0..4 {
            restored[c * orig_vol + v] /= sum;
        }
    }
    restored
}
