use crate::types::{InferenceOutput, QualityReport, Volume3D};
use anyhow::Result;
use png::{BitDepth, ColorType, Encoder};
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::Path;

fn select_mid_slice(mask_data: &[u8], shape: [usize; 3]) -> usize {
    let [h, w, s] = shape;
    let slice_len = h * w;
    let active: Vec<usize> = (0..s)
        .filter(|&k| mask_data[k * slice_len..(k + 1) * slice_len].iter().any(|&v| v > 0))
        .collect();
    if active.is_empty() {
        s / 2
    } else {
        active[active.len() / 2]
    }
}

fn magma_color(t: f32) -> [u8; 3] {
    let x = t.clamp(0.0, 1.0);
    if x < 0.33 {
        let u = x / 0.33;
        [(u * 120.0) as u8, (u * 28.0) as u8, (20.0 + u * 110.0) as u8]
    } else if x < 0.66 {
        let u = (x - 0.33) / 0.33;
        [(120.0 + u * 120.0) as u8, (28.0 + u * 80.0) as u8, (130.0 - u * 40.0) as u8]
    } else {
        let u = (x - 0.66) / 0.34;
        [(240.0 + u * 15.0) as u8, (108.0 + u * 140.0) as u8, (90.0 + u * 100.0) as u8]
    }
}

fn render_phase_row(
    vol: &Volume3D,
    out: &InferenceOutput,
    z: usize,
    rgb_buf: &mut [u8],
    stride_w: usize,
    row_offset: usize,
) {
    let [h, w, _] = vol.meta.shape;
    let slice_len = h * w;
    let sl = &vol.data[z * slice_len..(z + 1) * slice_len];
    let mk = &out.mask.data[z * slice_len..(z + 1) * slice_len];
    let ent = &out.entropy_map[z * slice_len..(z + 1) * slice_len];

    let mut vmin = f32::INFINITY;
    let mut vmax = f32::NEG_INFINITY;
    for &v in sl {
        vmin = vmin.min(v);
        vmax = vmax.max(v);
    }
    let inv = 1.0 / (vmax - vmin).max(1e-6);

    for i in 0..h {
        for j in 0..w {
            let idx = j * h + i;
            let g = (((sl[idx] - vmin) * inv).clamp(0.0, 1.0) * 255.0) as u8;
            let y = row_offset + i;

            // Col 0: Raw MRI
            let p0 = (y * stride_w + j) * 3;
            rgb_buf[p0] = g;
            rgb_buf[p0 + 1] = g;
            rgb_buf[p0 + 2] = g;

            // Col 1: Mask overlay (LV=Red, MYO=Green, RV=Blue)
            let p1 = (y * stride_w + (w + j)) * 3;
            let ov = match mk[idx] {
                1 => Some([239u8, 68, 68]),
                2 => Some([34u8, 197, 94]),
                3 => Some([59u8, 130, 246]),
                _ => None,
            };
            if let Some(c) = ov {
                rgb_buf[p1] = ((g as u16 * 45 + c[0] as u16 * 55) / 100) as u8;
                rgb_buf[p1 + 1] = ((g as u16 * 45 + c[1] as u16 * 55) / 100) as u8;
                rgb_buf[p1 + 2] = ((g as u16 * 45 + c[2] as u16 * 55) / 100) as u8;
            } else {
                rgb_buf[p1] = g;
                rgb_buf[p1 + 1] = g;
                rgb_buf[p1 + 2] = g;
            }

            // Col 2: Entropy uncertainty heatmap
            let p2 = (y * stride_w + (2 * w + j)) * 3;
            let ec = magma_color((ent[idx] / 0.7).clamp(0.0, 1.0));
            let alpha = (ent[idx] / 0.7).clamp(0.0, 0.75);
            rgb_buf[p2] = (g as f32 * (1.0 - alpha) + ec[0] as f32 * alpha) as u8;
            rgb_buf[p2 + 1] = (g as f32 * (1.0 - alpha) + ec[1] as f32 * alpha) as u8;
            rgb_buf[p2 + 2] = (g as f32 * (1.0 - alpha) + ec[2] as f32 * alpha) as u8;
        }
    }
}

pub fn render_study_qa_png(
    ed_vol: &Volume3D,
    es_vol: &Volume3D,
    ed_out: &InferenceOutput,
    es_out: &InferenceOutput,
    _qc: &QualityReport,
    out_path: &Path,
) -> Result<()> {
    let [h, w, _] = ed_vol.meta.shape;
    let total_w = w * 3;
    let total_h = h * 2;
    let mut rgb = vec![0u8; total_w * total_h * 3];

    let ed_z = select_mid_slice(&ed_out.mask.data, ed_out.mask.shape);
    let es_z = select_mid_slice(&es_out.mask.data, es_out.mask.shape);
    render_phase_row(ed_vol, ed_out, ed_z, &mut rgb, total_w, 0);
    render_phase_row(es_vol, es_out, es_z, &mut rgb, total_w, h);

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let file = File::create(out_path)?;
    let wtr = BufWriter::new(file);
    let mut enc = Encoder::new(wtr, total_w as u32, total_h as u32);
    enc.set_color(ColorType::Rgb);
    enc.set_depth(BitDepth::Eight);
    let mut writer = enc.write_header()?;
    writer.write_image_data(&rgb)?;
    Ok(())
}
