use crate::nifti::{check_alignment, load_nifti_3d, load_nifti_mask};
use crate::types::{LabelId, Mask3D, PatientStudyRecord, Volume3D};
use anyhow::{bail, Context, Result};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;

pub fn remap_acdc_to_canonical(mask: &Mask3D) -> Result<Mask3D> {
    let mut out = Vec::with_capacity(mask.data.len());
    for &v in &mask.data {
        let mapped = match v {
            0 => LabelId::Background.as_u8(),
            1 => LabelId::RvPool.as_u8(),
            2 => LabelId::Myocardium.as_u8(),
            3 => LabelId::LvPool.as_u8(),
            other => bail!("Unexpected ACDC ground-truth label ID: {other}"),
        };
        out.push(mapped);
    }
    Ok(Mask3D {
        data: out,
        shape: mask.shape,
    })
}

pub fn remap_canonical_to_acdc(mask: &Mask3D) -> Mask3D {
    let data = mask
        .data
        .iter()
        .map(|&v| match v {
            1 => 3, // LV -> ACDC 3
            2 => 2, // MYO -> ACDC 2
            3 => 1, // RV -> ACDC 1
            _ => 0,
        })
        .collect();
    Mask3D {
        data,
        shape: mask.shape,
    }
}

pub fn parse_info_cfg(cfg_path: &Path) -> Result<HashMap<String, String>> {
    let text = fs::read_to_string(cfg_path)
        .with_context(|| format!("Missing ACDC Info.cfg at {}", cfg_path.display()))?;
    let mut map = HashMap::new();
    for line in text.lines() {
        if let Some((k, v)) = line.split_once(':') {
            map.insert(k.trim().to_string(), v.trim().to_string());
        }
    }
    for req in ["ED", "ES", "Group", "NbFrame"] {
        if !map.contains_key(req) {
            bail!("Missing key '{req}' in {}", cfg_path.display());
        }
    }
    Ok(map)
}

pub fn discover_acdc_patients(dataset_root: &Path) -> Result<Vec<PatientStudyRecord>> {
    if !dataset_root.is_dir() {
        bail!("ACDC dataset root does not exist: {}", dataset_root.display());
    }
    let mut records = Vec::new();
    let mut seen: HashMap<String, String> = HashMap::new();

    for (folder, split_name) in [("training", "dev"), ("testing", "test")] {
        let split_dir = dataset_root.join(folder);
        if !split_dir.is_dir() {
            continue;
        }
        let mut pdirs: Vec<_> = fs::read_dir(&split_dir)?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        pdirs.sort();

        for pdir in pdirs {
            let pid = pdir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string();
            if let Some(prev) = seen.insert(pid.clone(), split_name.to_string()) {
                bail!("Patient ID {pid} appears in both {prev} and {split_name}");
            }
            let cfg = parse_info_cfg(&pdir.join("Info.cfg"))?;
            let ed_frame: usize = cfg["ED"].parse()?;
            let es_frame: usize = cfg["ES"].parse()?;
            let nb_frames: usize = cfg["NbFrame"].parse()?;

            let ed_img = pdir.join(format!("{pid}_frame{ed_frame:02}.nii.gz"));
            let es_img = pdir.join(format!("{pid}_frame{es_frame:02}.nii.gz"));
            if !ed_img.is_file() || !es_img.is_file() {
                bail!("Missing ED/ES NIfTI files for {pid}");
            }
            let ed_gt = pdir.join(format!("{pid}_frame{ed_frame:02}_gt.nii.gz"));
            let es_gt = pdir.join(format!("{pid}_frame{es_frame:02}_gt.nii.gz"));
            let cine_4d = pdir.join(format!("{pid}_4d.nii.gz"));

            records.push(PatientStudyRecord {
                patient_id: pid,
                split: split_name.to_string(),
                group: cfg["Group"].clone(),
                ed_frame,
                es_frame,
                nb_frames,
                height_cm: cfg.get("Height").and_then(|s| s.parse().ok()),
                weight_kg: cfg.get("Weight").and_then(|s| s.parse().ok()),
                ed_image_path: ed_img,
                ed_gt_path: if ed_gt.is_file() { Some(ed_gt) } else { None },
                es_image_path: es_img,
                es_gt_path: if es_gt.is_file() { Some(es_gt) } else { None },
                cine_4d_path: if cine_4d.is_file() { Some(cine_4d) } else { None },
            });
        }
    }

    if records.is_empty() {
        bail!("No patient directories found under {}", dataset_root.display());
    }
    Ok(records)
}

pub fn load_acdc_phase(rec: &PatientStudyRecord, phase: &str) -> Result<(Volume3D, Option<Mask3D>)> {
    let (img_p, gt_p) = if phase == "ED" {
        (&rec.ed_image_path, rec.ed_gt_path.as_ref())
    } else {
        (&rec.es_image_path, rec.es_gt_path.as_ref())
    };
    let vol = load_nifti_3d(img_p)?;
    let gt = match gt_p {
        Some(p) => {
            let (raw_gt, gt_meta) = load_nifti_mask(p)?;
            check_alignment(&vol.meta, &gt_meta)?;
            Some(remap_acdc_to_canonical(&raw_gt)?)
        }
        None => None,
    };
    Ok((vol, gt))
}

pub fn write_manifest_csv(records: &[PatientStudyRecord], out_path: &Path) -> Result<BTreeMap<(String, String), usize>> {
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut csv = String::from(
        "patient_id,split,group,ed_frame,es_frame,nb_frames,height_cm,weight_kg,ed_image_path,ed_gt_path,es_image_path,es_gt_path,cine_4d_path\n",
    );
    let mut counts = BTreeMap::new();
    for r in records {
        *counts.entry((r.split.clone(), r.group.clone())).or_insert(0) += 1;
        let h = r.height_cm.map(|v| format!("{v}")).unwrap_or_default();
        let w = r.weight_kg.map(|v| format!("{v}")).unwrap_or_default();
        let ed_gt = r.ed_gt_path.as_ref().map(|p| p.display().to_string()).unwrap_or_default();
        let es_gt = r.es_gt_path.as_ref().map(|p| p.display().to_string()).unwrap_or_default();
        let c4d = r.cine_4d_path.as_ref().map(|p| p.display().to_string()).unwrap_or_default();
        csv.push_str(&format!(
            "{},{},{},{},{},{},{},{},{},{},{},{},{}\n",
            r.patient_id,
            r.split,
            r.group,
            r.ed_frame,
            r.es_frame,
            r.nb_frames,
            h,
            w,
            r.ed_image_path.display(),
            ed_gt,
            r.es_image_path.display(),
            es_gt,
            c4d
        ));
    }
    fs::write(out_path, csv)?;
    Ok(counts)
}
