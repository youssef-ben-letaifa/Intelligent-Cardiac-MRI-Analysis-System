use anyhow::{bail, Context, Result};
use matrixmultiply::sgemm;
use rayon::prelude::*;
use safetensors::SafeTensors;
use sha2::{Digest, Sha256};
use std::fs;
use std::path::Path;

pub const EXPECTED_SAFETENSORS_SHA256: &str =
    "98b2a0b1867a19882a8326e48c9480fc06f481b0e847543a23f8ca40c88a8ae4";
pub const EXPECTED_MODEL_PT_SHA256: &str =
    "464ca796028831f6c9e2b1cdaebe9af002fc1d7f494f7a89a63f2079e38837a1";

#[derive(Clone)]
struct Tensor2DWeights {
    data: Vec<f32>,
    shape: Vec<usize>,
}

#[derive(Clone)]
struct ConvUnit {
    w: Vec<f32>,
    b: Vec<f32>,
    alpha: Option<f32>, // None when no ADN (final conv)
    in_c: usize,
    out_c: usize,
    k: usize,
    stride: usize,
    pad: usize,
    has_norm: bool,
}

#[derive(Clone)]
struct ResUnit {
    units: Vec<ConvUnit>,
    res_conv: Option<ConvUnit>,
}

#[derive(Clone)]
struct UpBlock {
    tconv_w: Vec<f32>,
    tconv_b: Vec<f32>,
    tconv_alpha: f32,
    tconv_in_c: usize,
    tconv_out_c: usize,
    res_unit: ResUnit,
}

#[derive(Clone)]
pub struct MonaiResidualUNet {
    enc0: ResUnit,
    enc1: ResUnit,
    enc2: ResUnit,
    enc3: ResUnit,
    bot: ResUnit,
    dec3: UpBlock,
    dec2: UpBlock,
    dec1: UpBlock,
    dec0: UpBlock,
    pub model_sha256: String,
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

fn get_tensor(st: &SafeTensors<'_>, name: &str) -> Result<Tensor2DWeights> {
    let view = st
        .tensor(name)
        .with_context(|| format!("Missing tensor '{name}' in safetensors"))?;
    let bytes = view.data();
    let mut data = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.as_chunks::<4>().0 {
        data.push(f32::from_le_bytes(*chunk));
    }
    Ok(Tensor2DWeights {
        data,
        shape: view.shape().to_vec(),
    })
}

fn load_conv_unit(
    st: &SafeTensors<'_>,
    prefix: &str,
    stride: usize,
    has_adn: bool,
) -> Result<ConvUnit> {
    let w = get_tensor(st, &format!("{prefix}.conv.weight"))?;
    let b = get_tensor(st, &format!("{prefix}.conv.bias"))?;
    let alpha = if has_adn {
        Some(get_tensor(st, &format!("{prefix}.adn.A.weight"))?.data[0])
    } else {
        None
    };
    Ok(ConvUnit {
        out_c: w.shape[0],
        in_c: w.shape[1],
        k: w.shape[2],
        pad: if w.shape[2] == 3 { 1 } else { 0 },
        stride,
        w: w.data,
        b: b.data,
        alpha,
        has_norm: has_adn,
    })
}

fn load_enc_res_unit(
    st: &SafeTensors<'_>,
    prefix: &str,
    stride0: usize,
    has_res_conv: bool,
) -> Result<ResUnit> {
    let u0 = load_conv_unit(st, &format!("{prefix}.conv.unit0"), stride0, true)?;
    let u1 = load_conv_unit(st, &format!("{prefix}.conv.unit1"), 1, true)?;
    let res_conv = if has_res_conv {
        let rw = get_tensor(st, &format!("{prefix}.residual.weight"))?;
        let rb = get_tensor(st, &format!("{prefix}.residual.bias"))?;
        Some(ConvUnit {
            out_c: rw.shape[0],
            in_c: rw.shape[1],
            k: rw.shape[2],
            pad: if rw.shape[2] == 3 { 1 } else { 0 },
            stride: stride0,
            w: rw.data,
            b: rb.data,
            alpha: None,
            has_norm: false,
        })
    } else {
        None
    };
    Ok(ResUnit {
        units: vec![u0, u1],
        res_conv,
    })
}

fn load_up_block(st: &SafeTensors<'_>, prefix: &str, final_no_adn: bool) -> Result<UpBlock> {
    let tw = get_tensor(st, &format!("{prefix}.0.conv.weight"))?;
    let tb = get_tensor(st, &format!("{prefix}.0.conv.bias"))?;
    let ta = get_tensor(st, &format!("{prefix}.0.adn.A.weight"))?.data[0];
    let u0 = load_conv_unit(st, &format!("{prefix}.1.conv.unit0"), 1, !final_no_adn)?;
    Ok(UpBlock {
        tconv_in_c: tw.shape[0],
        tconv_out_c: tw.shape[1],
        tconv_w: tw.data,
        tconv_b: tb.data,
        tconv_alpha: ta,
        res_unit: ResUnit {
            units: vec![u0],
            res_conv: None,
        },
    })
}

impl MonaiResidualUNet {
    pub fn load_from_bundle_dir(bundle_dir: &Path, verify_checksum: bool) -> Result<Self> {
        let models_dir = bundle_dir
            .join("ventricular_short_axis_3label")
            .join("models");
        let pt_path = models_dir.join("model.pt");
        if verify_checksum && pt_path.is_file() {
            let pt_bytes = fs::read(&pt_path)?;
            let pt_sha = sha256_hex(&pt_bytes);
            if pt_sha != EXPECTED_MODEL_PT_SHA256 {
                bail!(
                    "model.pt SHA-256 mismatch: expected {EXPECTED_MODEL_PT_SHA256}, got {pt_sha}"
                );
            }
        }

        let st_path = models_dir.join("model.safetensors");
        if !st_path.is_file() {
            bail!(
                "Missing {}. Run `./run.sh setup` to download and export model.safetensors.",
                st_path.display()
            );
        }
        let raw = fs::read(&st_path)?;
        let st_sha = sha256_hex(&raw);
        let st = SafeTensors::deserialize(&raw)?;

        Ok(Self {
            enc0: load_enc_res_unit(&st, "model.0", 2, true)?,
            enc1: load_enc_res_unit(&st, "model.1.submodule.0", 2, true)?,
            enc2: load_enc_res_unit(&st, "model.1.submodule.1.submodule.0", 2, true)?,
            enc3: load_enc_res_unit(
                &st,
                "model.1.submodule.1.submodule.1.submodule.0",
                2,
                true,
            )?,
            bot: load_enc_res_unit(
                &st,
                "model.1.submodule.1.submodule.1.submodule.1.submodule",
                1,
                true,
            )?,
            dec3: load_up_block(
                &st,
                "model.1.submodule.1.submodule.1.submodule.2",
                false,
            )?,
            dec2: load_up_block(&st, "model.1.submodule.1.submodule.2", false)?,
            dec1: load_up_block(&st, "model.1.submodule.2", false)?,
            dec0: load_up_block(&st, "model.2", true)?,
            model_sha256: st_sha,
        })
    }

    pub fn forward_2d(&self, input: &[f32], h: usize, w: usize) -> Vec<f32> {
        let (x0, h0, w0) = run_res_unit(&self.enc0, input, 1, h, w);
        let (x1, h1, w1) = run_res_unit(&self.enc1, &x0, 16, h0, w0);
        let (x2, h2, w2) = run_res_unit(&self.enc2, &x1, 32, h1, w1);
        let (x3, h3, w3) = run_res_unit(&self.enc3, &x2, 64, h2, w2);
        let (xb, hb, wb) = run_res_unit(&self.bot, &x3, 128, h3, w3);

        let c3 = concat_channels(&x3, 128, &xb, 256, hb * wb);
        let (d3, hd3, wd3) = run_up_block(&self.dec3, &c3, hb, wb);

        let c2 = concat_channels(&x2, 64, &d3, 64, hd3 * wd3);
        let (d2, hd2, wd2) = run_up_block(&self.dec2, &c2, hd3, wd3);

        let c1 = concat_channels(&x1, 32, &d2, 32, hd2 * wd2);
        let (d1, hd1, wd1) = run_up_block(&self.dec1, &c1, hd2, wd2);

        let c0 = concat_channels(&x0, 16, &d1, 16, hd1 * wd1);
        let (out, _, _) = run_up_block(&self.dec0, &c0, hd1, wd1);
        out
    }

    /// Replicates MONAI `SliceInferer(roi_size=(256, 256), spatial_dim=2)` in parallel across slices.
    /// Expects `vol_nifti` in NIfTI layout `[k * (h * w) + j * h + i]`, returns `[c * (h*w*s) + k*(h*w) + j*h + i]`.
    pub fn infer_volume_logits(&self, vol_nifti: &[f32], shape: [usize; 3]) -> Vec<f32> {
        let [h, w, s] = shape;
        let slice_len = h * w;

        let slice_results: Vec<Vec<f32>> = (0..s)
            .into_par_iter()
            .map(|k| {
                // Convert NIfTI slice (j*h + i) -> C row-major (i*w + j)
                let src = &vol_nifti[k * slice_len..(k + 1) * slice_len];
                let mut row_major = vec![0.0f32; slice_len];
                for i in 0..h {
                    for j in 0..w {
                        row_major[i * w + j] = src[j * h + i];
                    }
                }
                let logits_rm = infer_slice_sliding_256(&row_major, h, w, self);
                // Convert (4, h, w) row-major -> (4, h, w) NIfTI column-major per slice
                let mut out_nifti = vec![0.0f32; 4 * slice_len];
                for c in 0..4 {
                    for i in 0..h {
                        for j in 0..w {
                            out_nifti[c * slice_len + j * h + i] =
                                logits_rm[c * slice_len + i * w + j];
                        }
                    }
                }
                out_nifti
            })
            .collect();

        let total_vox = slice_len * s;
        let mut logits = vec![0.0f32; 4 * total_vox];
        for (k, sl) in slice_results.iter().enumerate() {
            for c in 0..4 {
                let dst_off = c * total_vox + k * slice_len;
                let src_off = c * slice_len;
                logits[dst_off..dst_off + slice_len]
                    .copy_from_slice(&sl[src_off..src_off + slice_len]);
            }
        }
        logits
    }
}

fn infer_slice_sliding_256(
    slice_rm: &[f32],
    h: usize,
    w: usize,
    net: &MonaiResidualUNet,
) -> Vec<f32> {
    const ROI: usize = 256;
    const STEP: usize = 192; // MONAI SlidingWindowInferer default overlap = 0.25 -> 256 * 0.75 = 192

    // Symmetric zero-padding if h < 256 or w < 256 (exact MONAI SlidingWindowInferer behavior)
    let pad_h = ROI.saturating_sub(h);
    let pad_w = ROI.saturating_sub(w);
    let pad_top = pad_h / 2;
    let pad_left = pad_w / 2;
    let ph = h + pad_h;
    let pw = w + pad_w;

    let mut padded = vec![0.0f32; ph * pw];
    for i in 0..h {
        let dst = (i + pad_top) * pw + pad_left;
        let src = i * w;
        padded[dst..dst + w].copy_from_slice(&slice_rm[src..src + w]);
    }

    if ph == ROI && pw == ROI {
        let out_pad = net.forward_2d(&padded, ROI, ROI);
        return crop_4ch_rm(&out_pad, ROI, ROI, pad_top, pad_left, h, w);
    }

    let y_starts = window_starts(ph, ROI, STEP);
    let x_starts = window_starts(pw, ROI, STEP);

    let mut accum = vec![0.0f32; 4 * ph * pw];
    let mut counts = vec![0.0f32; ph * pw];

    for &y0 in &y_starts {
        for &x0 in &x_starts {
            let mut patch = vec![0.0f32; ROI * ROI];
            for py in 0..ROI {
                let src = (y0 + py) * pw + x0;
                let dst = py * ROI;
                patch[dst..dst + ROI].copy_from_slice(&padded[src..src + ROI]);
            }
            let pred = net.forward_2d(&patch, ROI, ROI);
            for py in 0..ROI {
                for px in 0..ROI {
                    let g_idx = (y0 + py) * pw + (x0 + px);
                    let l_idx = py * ROI + px;
                    counts[g_idx] += 1.0;
                    for c in 0..4 {
                        accum[c * ph * pw + g_idx] += pred[c * ROI * ROI + l_idx];
                    }
                }
            }
        }
    }

    for i in 0..ph * pw {
        let inv = 1.0 / counts[i].max(1.0);
        for c in 0..4 {
            accum[c * ph * pw + i] *= inv;
        }
    }
    crop_4ch_rm(&accum, ph, pw, pad_top, pad_left, h, w)
}

fn window_starts(total: usize, roi: usize, step: usize) -> Vec<usize> {
    if total <= roi {
        return vec![0];
    }
    let mut starts = Vec::new();
    let mut pos = 0usize;
    while pos + roi < total {
        starts.push(pos);
        pos += step;
    }
    starts.push(total - roi);
    starts
}

fn crop_4ch_rm(
    buf: &[f32],
    ph: usize,
    pw: usize,
    top: usize,
    left: usize,
    h: usize,
    w: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; 4 * h * w];
    for c in 0..4 {
        for i in 0..h {
            let src = c * ph * pw + (top + i) * pw + left;
            let dst = c * h * w + i * w;
            out[dst..dst + w].copy_from_slice(&buf[src..src + w]);
        }
    }
    out
}

fn concat_channels(a: &[f32], ca: usize, b: &[f32], cb: usize, hw: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity((ca + cb) * hw);
    out.extend_from_slice(a);
    out.extend_from_slice(b);
    out
}

fn conv2d(unit: &ConvUnit, input: &[f32], h: usize, w: usize) -> (Vec<f32>, usize, usize) {
    let oh = (h + 2 * unit.pad - unit.k) / unit.stride + 1;
    let ow = (w + 2 * unit.pad - unit.k) / unit.stride + 1;
    let out_hw = oh * ow;
    let in_hw = h * w;
    let kk = unit.in_c * unit.k * unit.k;

    let mut out = vec![0.0f32; unit.out_c * out_hw];

    if unit.k == 1 && unit.stride == 1 && unit.pad == 0 {
        unsafe {
            sgemm(
                unit.out_c,
                unit.in_c,
                out_hw,
                1.0,
                unit.w.as_ptr(),
                unit.in_c as isize,
                1,
                input.as_ptr(),
                out_hw as isize,
                1,
                0.0,
                out.as_mut_ptr(),
                out_hw as isize,
                1,
            );
        }
    } else {
        let mut cols = vec![0.0f32; kk * out_hw];
        let k_sq = unit.k * unit.k;
        for ic in 0..unit.in_c {
            let ic_in = &input[ic * in_hw..(ic + 1) * in_hw];
            for ky in 0..unit.k {
                for kx in 0..unit.k {
                    let row = (ic * k_sq + ky * unit.k + kx) * out_hw;
                    for oy in 0..oh {
                        let iy = (oy * unit.stride + ky) as isize - unit.pad as isize;
                        if iy < 0 || iy >= h as isize {
                            continue;
                        }
                        let iy_u = iy as usize;
                        let dst_row = row + oy * ow;
                        let src_row = iy_u * w;
                        for ox in 0..ow {
                            let ix = (ox * unit.stride + kx) as isize - unit.pad as isize;
                            if ix >= 0 && ix < w as isize {
                                cols[dst_row + ox] = ic_in[src_row + ix as usize];
                            }
                        }
                    }
                }
            }
        }
        unsafe {
            sgemm(
                unit.out_c,
                kk,
                out_hw,
                1.0,
                unit.w.as_ptr(),
                kk as isize,
                1,
                cols.as_ptr(),
                out_hw as isize,
                1,
                0.0,
                out.as_mut_ptr(),
                out_hw as isize,
                1,
            );
        }
    }

    for oc in 0..unit.out_c {
        let bias = unit.b[oc];
        let sl = &mut out[oc * out_hw..(oc + 1) * out_hw];
        for v in sl {
            *v += bias;
        }
    }

    if unit.has_norm {
        instance_norm_2d(&mut out, unit.out_c, out_hw);
    }
    if let Some(alpha) = unit.alpha {
        prelu_inplace(&mut out, alpha);
    }
    (out, oh, ow)
}

#[allow(clippy::too_many_arguments)]
fn conv_transpose2d_s2(
    w: &[f32],
    b: &[f32],
    alpha: f32,
    in_c: usize,
    out_c: usize,
    input: &[f32],
    h: usize,
    w_dim: usize,
) -> (Vec<f32>, usize, usize) {
    let in_hw = h * w_dim;
    let oh = h * 2;
    let ow = w_dim * 2;
    let out_hw = oh * ow;
    let out_k = out_c * 9;

    // w has shape (in_c, out_c * 9) row-major -> w^T is (out_c * 9, in_c) with col-stride 1, row-stride out_k?
    // Wait: for row-major A(in_c, out_k), A^T(out_k, in_c) has rsa=1, csa=out_k!
    let mut cols = vec![0.0f32; out_k * in_hw];
    unsafe {
        sgemm(
            out_k,
            in_c,
            in_hw,
            1.0,
            w.as_ptr(),
            1,
            out_k as isize,
            input.as_ptr(),
            in_hw as isize,
            1,
            0.0,
            cols.as_mut_ptr(),
            in_hw as isize,
            1,
        );
    }

    let mut out = vec![0.0f32; out_c * out_hw];
    for oc in 0..out_c {
        let bias = b[oc];
        let oc_out = &mut out[oc * out_hw..(oc + 1) * out_hw];
        oc_out.fill(bias);
        for ky in 0..3 {
            for kx in 0..3 {
                let col_row = (oc * 9 + ky * 3 + kx) * in_hw;
                for iy in 0..h {
                    let oy = (iy * 2 + ky) as isize - 1;
                    if oy < 0 || oy >= oh as isize {
                        continue;
                    }
                    let oy_u = oy as usize;
                    for ix in 0..w_dim {
                        let ox = (ix * 2 + kx) as isize - 1;
                        if ox >= 0 && ox < ow as isize {
                            oc_out[oy_u * ow + ox as usize] += cols[col_row + iy * w_dim + ix];
                        }
                    }
                }
            }
        }
    }

    instance_norm_2d(&mut out, out_c, out_hw);
    prelu_inplace(&mut out, alpha);
    (out, oh, ow)
}

fn instance_norm_2d(data: &mut [f32], channels: usize, hw: usize) {
    const EPS: f32 = 1e-5;
    let n = hw as f32;
    for c in 0..channels {
        let ch = &mut data[c * hw..(c + 1) * hw];
        let mut sum = 0.0f64;
        for &v in ch.iter() {
            sum += v as f64;
        }
        let mean = (sum / n as f64) as f32;
        let mut var_sum = 0.0f64;
        for &v in ch.iter() {
            let d = (v - mean) as f64;
            var_sum += d * d;
        }
        let var = (var_sum / n as f64) as f32;
        let inv_std = 1.0 / (var + EPS).sqrt();
        for v in ch.iter_mut() {
            *v = (*v - mean) * inv_std;
        }
    }
}

fn prelu_inplace(data: &mut [f32], alpha: f32) {
    for v in data.iter_mut() {
        if *v < 0.0 {
            *v *= alpha;
        }
    }
}

fn run_res_unit(
    ru: &ResUnit,
    input: &[f32],
    _in_c: usize,
    h: usize,
    w: usize,
) -> (Vec<f32>, usize, usize) {
    let mut cur = input.to_vec();
    let mut ch = h;
    let mut cw = w;
    for u in &ru.units {
        let (next, nh, nw) = conv2d(u, &cur, ch, cw);
        cur = next;
        ch = nh;
        cw = nw;
    }
    if let Some(rc) = &ru.res_conv {
        let (res, rh, rw) = conv2d(rc, input, h, w);
        debug_assert_eq!((rh, rw), (ch, cw));
        for (a, b) in cur.iter_mut().zip(res.iter()) {
            *a += *b;
        }
    } else {
        for (a, b) in cur.iter_mut().zip(input.iter()) {
            *a += *b;
        }
    }
    (cur, ch, cw)
}

fn run_up_block(ub: &UpBlock, input: &[f32], h: usize, w: usize) -> (Vec<f32>, usize, usize) {
    let (up, uh, uw) = conv_transpose2d_s2(
        &ub.tconv_w,
        &ub.tconv_b,
        ub.tconv_alpha,
        ub.tconv_in_c,
        ub.tconv_out_c,
        input,
        h,
        w,
    );
    run_res_unit(&ub.res_unit, &up, ub.tconv_out_c, uh, uw)
}
