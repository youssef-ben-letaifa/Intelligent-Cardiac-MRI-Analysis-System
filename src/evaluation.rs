use crate::types::{LabelId, Mask3D};
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct StructureSegMetrics {
    pub structure: String,
    pub label_id: u8,
    pub pred_voxels: usize,
    pub gt_voxels: usize,
    pub empty_pred: bool,
    pub dice: f64,
    pub hd95_mm: f64,
    pub assd_mm: f64,
    pub surface_dice_2mm: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct AgreementStats {
    pub n: usize,
    pub mae: f64,
    pub rmse: f64,
    pub bias: f64,
    pub sd_diff: f64,
    pub loa_lower: f64,
    pub loa_upper: f64,
}

fn surface_voxels(bin: &[bool], shape: [usize; 3]) -> Vec<bool> {
    let [h, w, s] = shape;
    let mut surf = vec![false; bin.len()];
    for k in 0..s {
        for j in 0..w {
            for i in 0..h {
                let idx = (k * w + j) * h + i;
                if !bin[idx] {
                    continue;
                }
                let on_border = i == 0
                    || i + 1 == h
                    || j == 0
                    || j + 1 == w
                    || k == 0
                    || k + 1 == s
                    || !bin[(k * w + j) * h + (i - 1)]
                    || !bin[(k * w + j) * h + (i + 1)]
                    || !bin[(k * w + (j - 1)) * h + i]
                    || !bin[(k * w + (j + 1)) * h + i]
                    || !bin[((k - 1) * w + j) * h + i]
                    || !bin[((k + 1) * w + j) * h + i];
                surf[idx] = on_border;
            }
        }
    }
    surf
}

/// 1D squared Euclidean distance transform (Felzenszwalb & Huttenlocher) with physical spacing `step`.
fn dt_1d(f: &[f64], step: f64) -> Vec<f64> {
    let n = f.len();
    let mut d = vec![0.0f64; n];
    let mut v = vec![0usize; n];
    let mut z = vec![0.0f64; n + 1];
    let s2 = step * step;
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;

    for q in 1..n {
        let mut s;
        loop {
            let r = v[k];
            let fq = f[q];
            let fr = f[r];
            s = ((fq + (q * q) as f64 * s2) - (fr + (r * r) as f64 * s2))
                / (2.0 * (q as f64 - r as f64) * s2);
            if s <= z[k] {
                if k == 0 {
                    break;
                }
                k -= 1;
            } else {
                break;
            }
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = f64::INFINITY;
    }

    let mut k2 = 0usize;
    for (q, dq) in d.iter_mut().enumerate() {
        while z[k2 + 1] < q as f64 {
            k2 += 1;
        }
        let r = v[k2];
        let diff = (q as f64 - r as f64) * step;
        *dq = diff * diff + f[r];
    }
    d
}

/// Exact 3D Euclidean distance transform (in mm) to `true` voxels in `target`.
fn edt_3d_mm(target: &[bool], shape: [usize; 3], spacing_mm: [f32; 3]) -> Vec<f64> {
    let [h, w, s] = shape;
    let inf = 1e18f64;
    let mut grid: Vec<f64> = target.iter().map(|&t| if t { 0.0 } else { inf }).collect();

    // Pass along i (axis 0)
    for k in 0..s {
        for j in 0..w {
            let off = (k * w + j) * h;
            let res = dt_1d(&grid[off..off + h], spacing_mm[0] as f64);
            grid[off..off + h].copy_from_slice(&res);
        }
    }
    // Pass along j (axis 1)
    let mut line_j = vec![0.0f64; w];
    for k in 0..s {
        for i in 0..h {
            for j in 0..w {
                line_j[j] = grid[(k * w + j) * h + i];
            }
            let res = dt_1d(&line_j, spacing_mm[1] as f64);
            for j in 0..w {
                grid[(k * w + j) * h + i] = res[j];
            }
        }
    }
    // Pass along k (axis 2)
    let mut line_k = vec![0.0f64; s];
    for j in 0..w {
        for i in 0..h {
            for k in 0..s {
                line_k[k] = grid[(k * w + j) * h + i];
            }
            let res = dt_1d(&line_k, spacing_mm[2] as f64);
            for k in 0..s {
                grid[(k * w + j) * h + i] = res[k].sqrt();
            }
        }
    }
    grid
}

pub fn compute_volume_segmentation_metrics(
    pred: &Mask3D,
    gt: &Mask3D,
    spacing_mm: [f32; 3],
    surface_tol_mm: f64,
) -> Vec<StructureSegMetrics> {
    let mut rows = Vec::with_capacity(3);
    for &cid in &LabelId::FOREGROUND {
        let lbl = cid.as_u8();
        let p_bin: Vec<bool> = pred.data.iter().map(|&v| v == lbl).collect();
        let g_bin: Vec<bool> = gt.data.iter().map(|&v| v == lbl).collect();
        let p_vox = p_bin.iter().filter(|&&b| b).count();
        let g_vox = g_bin.iter().filter(|&&b| b).count();

        let (dice, hd95, assd, sdice) = if p_vox == 0 && g_vox == 0 {
            (1.0, 0.0, 0.0, 1.0)
        } else if p_vox == 0 || g_vox == 0 {
            (0.0, f64::NAN, f64::NAN, 0.0)
        } else {
            let inter = p_bin
                .iter()
                .zip(g_bin.iter())
                .filter(|(&a, &b)| a && b)
                .count();
            let dice = (2.0 * inter as f64) / (p_vox + g_vox) as f64;
            let p_surf = surface_voxels(&p_bin, pred.shape);
            let g_surf = surface_voxels(&g_bin, gt.shape);
            let dt_g = edt_3d_mm(&g_surf, gt.shape, spacing_mm);
            let dt_p = edt_3d_mm(&p_surf, pred.shape, spacing_mm);

            let d_pg: Vec<f64> = p_surf
                .iter()
                .enumerate()
                .filter_map(|(i, &s)| if s { Some(dt_g[i]) } else { None })
                .collect();
            let d_gp: Vec<f64> = g_surf
                .iter()
                .enumerate()
                .filter_map(|(i, &s)| if s { Some(dt_p[i]) } else { None })
                .collect();

            let mut all_d = d_pg.clone();
            all_d.extend_from_slice(&d_gp);
            all_d.sort_by(|a, b| a.total_cmp(b));

            let hd95 = percentile_linear(&all_d, 0.95);
            let mean_pg = d_pg.iter().sum::<f64>() / d_pg.len().max(1) as f64;
            let mean_gp = d_gp.iter().sum::<f64>() / d_gp.len().max(1) as f64;
            let assd = 0.5 * (mean_pg + mean_gp);
            let within = all_d.iter().filter(|&&d| d <= surface_tol_mm).count();
            let sdice = within as f64 / all_d.len().max(1) as f64;
            (dice, hd95, assd, sdice)
        };

        rows.push(StructureSegMetrics {
            structure: cid.name().to_string(),
            label_id: lbl,
            pred_voxels: p_vox,
            gt_voxels: g_vox,
            empty_pred: p_vox == 0,
            dice,
            hd95_mm: hd95,
            assd_mm: assd,
            surface_dice_2mm: sdice,
        });
    }
    rows
}

fn percentile_linear(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

pub fn compute_agreement_stats(pred: &[f64], gt: &[f64]) -> AgreementStats {
    let diffs: Vec<f64> = pred.iter().zip(gt.iter()).map(|(p, g)| p - g).collect();
    let n = diffs.len();
    if n == 0 {
        return AgreementStats {
            n: 0,
            mae: f64::NAN,
            rmse: f64::NAN,
            bias: f64::NAN,
            sd_diff: f64::NAN,
            loa_lower: f64::NAN,
            loa_upper: f64::NAN,
        };
    }
    let bias = diffs.iter().sum::<f64>() / n as f64;
    let mae = diffs.iter().map(|d| d.abs()).sum::<f64>() / n as f64;
    let rmse = (diffs.iter().map(|d| d * d).sum::<f64>() / n as f64).sqrt();
    let sd_diff = if n > 1 {
        let var = diffs.iter().map(|d| (d - bias).powi(2)).sum::<f64>() / (n - 1) as f64;
        var.sqrt()
    } else {
        0.0
    };
    AgreementStats {
        n,
        mae,
        rmse,
        bias,
        sd_diff,
        loa_lower: bias - 1.96 * sd_diff,
        loa_upper: bias + 1.96 * sd_diff,
    }
}

pub fn compute_roc_auc(y_true: &[u8], scores: &[f64]) -> f64 {
    let n_pos = y_true.iter().filter(|&&y| y == 1).count();
    let n_neg = y_true.len() - n_pos;
    if n_pos == 0 || n_neg == 0 {
        return f64::NAN;
    }
    let mut pairs: Vec<(f64, u8)> = scores.iter().copied().zip(y_true.iter().copied()).collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    // Mann-Whitney U with average rank for ties
    let mut rank_sum_pos = 0.0f64;
    let mut i = 0usize;
    while i < pairs.len() {
        let mut j = i + 1;
        while j < pairs.len() && (pairs[j].0 - pairs[i].0).abs() <= 1e-12 {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + 1) as f64 + j as f64);
        for item in &pairs[i..j] {
            if item.1 == 1 {
                rank_sum_pos += avg_rank;
            }
        }
        i = j;
    }
    let u = rank_sum_pos - (n_pos * (n_pos + 1)) as f64 / 2.0;
    u / (n_pos * n_neg) as f64
}
