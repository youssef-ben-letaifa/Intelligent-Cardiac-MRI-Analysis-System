use crate::types::{Mask3D, Volume3D, Volume4D, VolumeMetadata};
use anyhow::{anyhow, bail, Context, Result};
use byteorder::{BigEndian, ByteOrder, LittleEndian};
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;

const NIFTI_HEADER_SIZE: usize = 348;

#[derive(Debug, Clone, Copy)]
enum Endian {
    Little,
    Big,
}

fn read_i16(buf: &[u8], off: usize, e: Endian) -> i16 {
    match e {
        Endian::Little => LittleEndian::read_i16(&buf[off..off + 2]),
        Endian::Big => BigEndian::read_i16(&buf[off..off + 2]),
    }
}

fn read_i32(buf: &[u8], off: usize, e: Endian) -> i32 {
    match e {
        Endian::Little => LittleEndian::read_i32(&buf[off..off + 4]),
        Endian::Big => BigEndian::read_i32(&buf[off..off + 4]),
    }
}

fn read_f32(buf: &[u8], off: usize, e: Endian) -> f32 {
    match e {
        Endian::Little => LittleEndian::read_f32(&buf[off..off + 4]),
        Endian::Big => BigEndian::read_f32(&buf[off..off + 4]),
    }
}

fn read_f64(buf: &[u8], off: usize, e: Endian) -> f64 {
    match e {
        Endian::Little => LittleEndian::read_f64(&buf[off..off + 8]),
        Endian::Big => BigEndian::read_f64(&buf[off..off + 8]),
    }
}

fn detect_endian(hdr: &[u8]) -> Result<Endian> {
    let sizeof_le = LittleEndian::read_i32(&hdr[0..4]);
    let sizeof_be = BigEndian::read_i32(&hdr[0..4]);
    if sizeof_le == 348 {
        Ok(Endian::Little)
    } else if sizeof_be == 348 {
        Ok(Endian::Big)
    } else {
        let ndim_le = LittleEndian::read_i16(&hdr[40..42]);
        let ndim_be = BigEndian::read_i16(&hdr[40..42]);
        if (1..=7).contains(&ndim_le) {
            Ok(Endian::Little)
        } else if (1..=7).contains(&ndim_be) {
            Ok(Endian::Big)
        } else {
            bail!("Invalid NIfTI-1 header (sizeof_hdr={sizeof_le}, ndim={ndim_le})");
        }
    }
}

fn quat_to_affine(
    b: f32,
    c: f32,
    d: f32,
    qx: f32,
    qy: f32,
    qz: f32,
    pixdim: &[f32; 8],
) -> [[f32; 4]; 4] {
    let a_sq = (1.0 - (b * b + c * c + d * d)).max(0.0);
    let a = a_sq.sqrt();
    let r = [
        [
            a * a + b * b - c * c - d * d,
            2.0 * (b * c - a * d),
            2.0 * (b * d + a * c),
        ],
        [
            2.0 * (b * c + a * d),
            a * a + c * c - b * b - d * d,
            2.0 * (c * d - a * b),
        ],
        [
            2.0 * (b * d - a * c),
            2.0 * (c * d + a * b),
            a * a + d * d - b * b - c * c,
        ],
    ];
    let qfac = if pixdim[0] < 0.0 { -1.0 } else { 1.0 };
    let sx = pixdim[1].abs().max(1e-6);
    let sy = pixdim[2].abs().max(1e-6);
    let sz = pixdim[3].abs().max(1e-6) * qfac;
    [
        [r[0][0] * sx, r[0][1] * sy, r[0][2] * sz, qx],
        [r[1][0] * sx, r[1][1] * sy, r[1][2] * sz, qy],
        [r[2][0] * sx, r[2][1] * sy, r[2][2] * sz, qz],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn affine_to_axcodes(aff: &[[f32; 4]; 4]) -> [String; 3] {
    let pos_labels = ["R", "A", "S"];
    let neg_labels = ["L", "P", "I"];
    let mut codes = [String::new(), String::new(), String::new()];
    for col in 0..3 {
        let mut best_row = 0;
        let mut best_abs = -1.0f32;
        for (row, r_vals) in aff.iter().enumerate().take(3) {
            let v = r_vals[col].abs();
            if v > best_abs {
                best_abs = v;
                best_row = row;
            }
        }
        let val = aff[best_row][col];
        codes[col] = if val >= 0.0 {
            pos_labels[best_row].to_string()
        } else {
            neg_labels[best_row].to_string()
        };
    }
    codes
}

fn decode_voxels(raw: &[u8], datatype: i16, count: usize, e: Endian) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(count);
    match datatype {
        2 => {
            if raw.len() < count {
                bail!("Truncated uint8 NIfTI payload");
            }
            out.extend(raw[..count].iter().map(|&v| v as f32));
        }
        256 => {
            if raw.len() < count {
                bail!("Truncated int8 NIfTI payload");
            }
            out.extend(raw[..count].iter().map(|&v| (v as i8) as f32));
        }
        4 => {
            if raw.len() < count * 2 {
                bail!("Truncated int16 NIfTI payload");
            }
            for i in 0..count {
                out.push(read_i16(raw, i * 2, e) as f32);
            }
        }
        512 => {
            if raw.len() < count * 2 {
                bail!("Truncated uint16 NIfTI payload");
            }
            for i in 0..count {
                let v = match e {
                    Endian::Little => LittleEndian::read_u16(&raw[i * 2..i * 2 + 2]),
                    Endian::Big => BigEndian::read_u16(&raw[i * 2..i * 2 + 2]),
                };
                out.push(v as f32);
            }
        }
        8 => {
            if raw.len() < count * 4 {
                bail!("Truncated int32 NIfTI payload");
            }
            for i in 0..count {
                out.push(read_i32(raw, i * 4, e) as f32);
            }
        }
        16 => {
            if raw.len() < count * 4 {
                bail!("Truncated float32 NIfTI payload");
            }
            for i in 0..count {
                out.push(read_f32(raw, i * 4, e));
            }
        }
        64 => {
            if raw.len() < count * 8 {
                bail!("Truncated float64 NIfTI payload");
            }
            for i in 0..count {
                out.push(read_f64(raw, i * 8, e) as f32);
            }
        }
        other => bail!("Unsupported NIfTI datatype code: {other}"),
    }
    Ok(out)
}

pub fn read_nifti_bytes(bytes: &[u8], source_path: Option<&Path>) -> Result<(Vec<f32>, [usize; 4], VolumeMetadata)> {
    let raw_bytes: Vec<u8> = if bytes.len() >= 2 && bytes[0] == 0x1f && bytes[1] == 0x8b {
        let mut decoder = GzDecoder::new(bytes);
        let mut decompressed = Vec::new();
        decoder
            .read_to_end(&mut decompressed)
            .context("Failed to gunzip NIfTI stream")?;
        decompressed
    } else {
        bytes.to_vec()
    };

    if raw_bytes.len() < NIFTI_HEADER_SIZE {
        bail!("File smaller than 348-byte NIfTI-1 header");
    }
    let hdr = &raw_bytes[..NIFTI_HEADER_SIZE];
    let endian = detect_endian(hdr)?;

    let ndim = read_i16(hdr, 40, endian);
    if !(3..=4).contains(&ndim) {
        bail!("Expected 3D or 4D NIfTI volume, got ndim={ndim}");
    }
    let dim_x = read_i16(hdr, 42, endian) as usize;
    let dim_y = read_i16(hdr, 44, endian) as usize;
    let dim_z = read_i16(hdr, 46, endian) as usize;
    let dim_t = if ndim == 4 {
        (read_i16(hdr, 48, endian).max(1)) as usize
    } else {
        1
    };

    let datatype = read_i16(hdr, 70, endian);
    let mut pixdim = [0.0f32; 8];
    for (idx, p) in pixdim.iter_mut().enumerate() {
        *p = read_f32(hdr, 76 + idx * 4, endian);
    }
    let vox_offset = (read_f32(hdr, 108, endian) as usize).max(NIFTI_HEADER_SIZE);
    let scl_slope = read_f32(hdr, 112, endian);
    let scl_inter = read_f32(hdr, 116, endian);

    let qform_code = read_i16(hdr, 252, endian);
    let sform_code = read_i16(hdr, 254, endian);
    let affine = if sform_code > 0 {
        [
            [
                read_f32(hdr, 280, endian),
                read_f32(hdr, 284, endian),
                read_f32(hdr, 288, endian),
                read_f32(hdr, 292, endian),
            ],
            [
                read_f32(hdr, 296, endian),
                read_f32(hdr, 300, endian),
                read_f32(hdr, 304, endian),
                read_f32(hdr, 308, endian),
            ],
            [
                read_f32(hdr, 312, endian),
                read_f32(hdr, 316, endian),
                read_f32(hdr, 320, endian),
                read_f32(hdr, 324, endian),
            ],
            [0.0, 0.0, 0.0, 1.0],
        ]
    } else if qform_code > 0 {
        quat_to_affine(
            read_f32(hdr, 256, endian),
            read_f32(hdr, 260, endian),
            read_f32(hdr, 264, endian),
            read_f32(hdr, 268, endian),
            read_f32(hdr, 272, endian),
            read_f32(hdr, 276, endian),
            &pixdim,
        )
    } else {
        [
            [pixdim[1].max(1.0), 0.0, 0.0, 0.0],
            [0.0, pixdim[2].max(1.0), 0.0, 0.0],
            [0.0, 0.0, pixdim[3].max(1.0), 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    };

    let spacing_mm = [
        pixdim[1].abs(),
        pixdim[2].abs(),
        pixdim[3].abs(),
    ];
    if spacing_mm.iter().any(|&s| s <= 0.0 || !s.is_finite()) {
        bail!("Non-positive voxel spacing in NIfTI: {:?}", spacing_mm);
    }

    if vox_offset > raw_bytes.len() {
        bail!("NIfTI vox_offset ({vox_offset}) exceeds file size ({})", raw_bytes.len());
    }

    let total_vox = dim_x * dim_y * dim_z * dim_t;
    let mut data = decode_voxels(&raw_bytes[vox_offset..], datatype, total_vox, endian)?;
    if scl_slope != 0.0 && scl_slope.is_finite() && (scl_slope != 1.0 || scl_inter != 0.0) {
        let inter = if scl_inter.is_finite() { scl_inter } else { 0.0 };
        for v in &mut data {
            *v = *v * scl_slope + inter;
        }
    }
    if data.iter().any(|v| !v.is_finite()) {
        bail!("Non-finite voxel values detected in NIfTI payload");
    }

    let meta = VolumeMetadata {
        shape: [dim_x, dim_y, dim_z],
        spacing_mm,
        affine,
        axis_codes: affine_to_axcodes(&affine),
        time_step_sec: if pixdim[4] > 0.0 { pixdim[4] } else { 1.0 },
        source_path: source_path.map(|p| p.to_path_buf()),
    };
    Ok((data, [dim_x, dim_y, dim_z, dim_t], meta))
}

pub fn load_nifti_3d(path: &Path) -> Result<Volume3D> {
    let bytes = fs::read(path).with_context(|| format!("Failed to read NIfTI {}", path.display()))?;
    let (data, dims, meta) = read_nifti_bytes(&bytes, Some(path))?;
    if dims[3] != 1 {
        bail!(
            "Expected 3D NIfTI at {}, got 4D shape {:?}",
            path.display(),
            dims
        );
    }
    Ok(Volume3D { data, meta })
}

pub fn load_nifti_4d(path: &Path) -> Result<Volume4D> {
    let bytes = fs::read(path).with_context(|| format!("Failed to read 4D NIfTI {}", path.display()))?;
    let (data, dims, meta) = read_nifti_bytes(&bytes, Some(path))?;
    let frame_vox = dims[0] * dims[1] * dims[2];
    let num_frames = dims[3];
    let mut frames = Vec::with_capacity(num_frames);
    for t in 0..num_frames {
        let start = t * frame_vox;
        frames.push(Volume3D {
            data: data[start..start + frame_vox].to_vec(),
            meta: meta.clone(),
        });
    }
    Ok(Volume4D {
        frames,
        meta,
        num_frames,
    })
}

pub fn load_nifti_mask(path: &Path) -> Result<(Mask3D, VolumeMetadata)> {
    let vol = load_nifti_3d(path)?;
    let data = vol.data.iter().map(|&v| v.round().clamp(0.0, 255.0) as u8).collect();
    let shape = vol.meta.shape;
    Ok((Mask3D { data, shape }, vol.meta))
}

pub fn check_alignment(a: &VolumeMetadata, b: &VolumeMetadata) -> Result<()> {
    if a.shape != b.shape {
        bail!("Shape mismatch: {:?} vs {:?}", a.shape, b.shape);
    }
    for i in 0..3 {
        if (a.spacing_mm[i] - b.spacing_mm[i]).abs() > 1e-3 {
            bail!("Spacing mismatch: {:?} vs {:?}", a.spacing_mm, b.spacing_mm);
        }
    }
    for r in 0..4 {
        for c in 0..4 {
            if (a.affine[r][c] - b.affine[r][c]).abs() > 1e-2 {
                bail!("Affine mismatch at ({r}, {c})");
            }
        }
    }
    Ok(())
}

pub fn encode_nifti_mask_gz(mask: &Mask3D, meta: &VolumeMetadata) -> Result<Vec<u8>> {
    if mask.shape != meta.shape {
        bail!(
            "Mask shape {:?} does not match metadata {:?}",
            mask.shape,
            meta.shape
        );
    }
    let mut hdr = [0u8; 352];
    LittleEndian::write_i32(&mut hdr[0..4], 348);
    LittleEndian::write_i16(&mut hdr[40..42], 3);
    LittleEndian::write_i16(&mut hdr[42..44], meta.shape[0] as i16);
    LittleEndian::write_i16(&mut hdr[44..46], meta.shape[1] as i16);
    LittleEndian::write_i16(&mut hdr[46..48], meta.shape[2] as i16);
    LittleEndian::write_i16(&mut hdr[48..50], 1);
    LittleEndian::write_i16(&mut hdr[70..72], 2); // DT_UINT8
    LittleEndian::write_i16(&mut hdr[72..74], 8);
    LittleEndian::write_f32(&mut hdr[76..80], 1.0);
    LittleEndian::write_f32(&mut hdr[80..84], meta.spacing_mm[0]);
    LittleEndian::write_f32(&mut hdr[84..88], meta.spacing_mm[1]);
    LittleEndian::write_f32(&mut hdr[88..92], meta.spacing_mm[2]);
    LittleEndian::write_f32(&mut hdr[108..112], 352.0);
    LittleEndian::write_f32(&mut hdr[112..116], 1.0);
    LittleEndian::write_i16(&mut hdr[252..254], 0); // qform_code=0
    LittleEndian::write_i16(&mut hdr[254..256], 1); // sform_code=1
    for r in 0..3 {
        for c in 0..4 {
            LittleEndian::write_f32(&mut hdr[280 + (r * 4 + c) * 4..284 + (r * 4 + c) * 4], meta.affine[r][c]);
        }
    }
    hdr[344..348].copy_from_slice(b"n+1\0");

    let mut enc = GzEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&hdr)?;
    enc.write_all(&mask.data)?;
    enc.finish().map_err(|e| anyhow!("Failed to gzip NIfTI mask: {e}"))
}

pub fn save_nifti_mask(mask: &Mask3D, meta: &VolumeMetadata, out_path: &Path) -> Result<()> {
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let gz = encode_nifti_mask_gz(mask, meta)?;
    let mut file = File::create(out_path)?;
    file.write_all(&gz)?;
    Ok(())
}
