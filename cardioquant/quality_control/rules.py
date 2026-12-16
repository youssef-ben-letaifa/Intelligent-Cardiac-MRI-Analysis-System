"""Pure-NumPy anatomical, cross-phase physical, and uncertainty QC features."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.ndimage import label as cc_label

from cardioquant.types import (
    FOREGROUND_LABELS,
    InferenceOutput,
    LabelId,
    QualityCheckItem,
    StudyQuantification,
)

DEFAULT_QC_THRESHOLDS: dict[str, float] = {
    "mass_rel_diff_warn": 0.15,
    "mass_rel_diff_fail": 0.30,
    "lv_myo_contact_min": 0.55,
    "tta_disagreement_warn": 0.12,
    "tta_disagreement_fail": 0.25,
    "spurious_fragment_warn": 0.05,
    "spurious_fragment_fail": 0.15,
    "internal_slice_gaps_fail": 1.0,
}


def _connected_component_stats(binary_mask: np.ndarray) -> tuple[int, float]:
    """Return (extra_components, fragment_voxel_fraction) for a 3D binary mask."""
    total_vox = int(np.sum(binary_mask))
    if total_vox == 0:
        return 0, 1.0
    labeled, num_cc = cc_label(binary_mask)
    if num_cc <= 1:
        return 0, 0.0
    counts = np.bincount(labeled.ravel())[1:]
    largest = int(counts.max())
    return int(num_cc - 1), float((total_vox - largest) / total_vox)


def _internal_slice_gaps(binary_mask: np.ndarray) -> int:
    """Count empty interior slices bounded above and below by active slices."""
    active = np.where(np.any(binary_mask, axis=(0, 1)))[0]
    if len(active) <= 1:
        return 0
    z_min, z_max = int(active.min()), int(active.max())
    span = binary_mask[:, :, z_min : z_max + 1]
    present = np.any(span, axis=(0, 1))
    return int(np.sum(~present))


def _max_interior_area_jump(binary_mask: np.ndarray) -> float:
    """Compute max relative area change between consecutive active interior slices."""
    areas = np.sum(binary_mask, axis=(0, 1)).astype(np.float64)
    active = np.where(areas > 0)[0]
    if len(active) <= 2:
        return 0.0
    # Exclude first/last active slice (apex/base naturally taper)
    interior = areas[active[1:-1]]
    if len(interior) <= 1:
        return 0.0
    diffs = np.abs(np.diff(interior))
    denoms = np.maximum(interior[:-1], interior[1:])
    ratios = np.where(denoms > 0, diffs / denoms, 0.0)
    return float(np.max(ratios))


def _lv_myo_contact_fraction(mask: np.ndarray) -> float:
    """Compute fraction of LV pool perimeter voxels adjacent to LV myocardium."""
    lv = mask == int(LabelId.LV_POOL)
    myo = mask == int(LabelId.MYOCARDIUM)
    if not np.any(lv):
        return 0.0
    slice_scores: list[float] = []
    # Check 2D in-plane ring around LV on each slice containing LV
    for z in range(mask.shape[2]):
        lv_z = lv[:, :, z]
        if int(np.sum(lv_z)) < 15:
            continue
        dilated = binary_dilation(lv_z, iterations=1)
        rim = np.logical_and(dilated, ~lv_z)
        rim_count = int(np.sum(rim))
        if rim_count == 0:
            continue
        touch = int(np.sum(np.logical_and(rim, myo[:, :, z])))
        slice_scores.append(float(touch / rim_count))
    if not slice_scores:
        return 0.0
    return float(np.median(slice_scores))


def _uncertainty_stats(output: InferenceOutput) -> tuple[float, float, float]:
    """Compute (mean_fg_entropy, mean_fg_margin_unc, mean_fg_conf_risk) on foreground rim."""
    fg = output.mask > 0
    if not np.any(fg):
        return 1.0, 1.0, 1.0
    rim_fg = np.zeros_like(fg)
    for z in range(fg.shape[2]):
        if np.any(fg[:, :, z]):
            rim_fg[:, :, z] = binary_dilation(fg[:, :, z], iterations=2)

    probs_fg = output.probabilities[:, rim_fg]  # (4, N)
    ent_fg = float(np.mean(output.entropy_map[rim_fg]))
    sorted_p = np.sort(probs_fg, axis=0)
    margin_unc = float(np.mean(1.0 - (sorted_p[-1] - sorted_p[-2])))
    conf_risk = float(np.mean(1.0 - sorted_p[-1]))
    return ent_fg, margin_unc, conf_risk


def extract_qc_features(
    ed_out: InferenceOutput,
    es_out: InferenceOutput,
    quant: StudyQuantification,
) -> dict[str, float]:
    """Extract ground-truth-free anatomical, physical, and uncertainty QC features."""
    extra_cc_total = 0
    frag_fracs: list[float] = []
    slice_gaps_total = 0
    max_area_jump = 0.0
    min_struct_vox = float("inf")

    for out in (ed_out, es_out):
        for cid in FOREGROUND_LABELS:
            bin_mask = out.mask == int(cid)
            vox = int(np.sum(bin_mask))
            min_struct_vox = min(min_struct_vox, float(vox))
            extra_cc, frag = _connected_component_stats(bin_mask)
            extra_cc_total += extra_cc
            frag_fracs.append(frag)
            slice_gaps_total += _internal_slice_gaps(bin_mask)
            max_area_jump = max(max_area_jump, _max_interior_area_jump(bin_mask))

    min_lv_myo_contact = min(
        _lv_myo_contact_fraction(ed_out.mask),
        _lv_myo_contact_fraction(es_out.mask),
    )

    ed_ent, ed_margin, ed_conf = _uncertainty_stats(ed_out)
    es_ent, es_margin, es_conf = _uncertainty_stats(es_out)

    all_tta_dices = list(ed_out.tta_structure_dice.values()) + list(
        es_out.tta_structure_dice.values()
    )
    tta_dis_mean = float(1.0 - np.mean(all_tta_dices)) if all_tta_dices else 0.0
    tta_dis_max = float(1.0 - np.min(all_tta_dices)) if all_tta_dices else 0.0
    tta_rv_es = float(1.0 - es_out.tta_structure_dice.get("rv_pool", 1.0))

    lv_ef_invalid = float(quant.lv_ef_pct <= 0.0 or quant.lv_ef_pct >= 85.0)
    rv_ef_invalid = float(quant.rv_ef_pct < -5.0 or quant.rv_ef_pct >= 85.0)

    return {
        "min_struct_voxels": 0.0 if min_struct_vox == float("inf") else float(min_struct_vox),
        "total_extra_components": float(extra_cc_total),
        "max_fragment_fraction": float(max(frag_fracs)) if frag_fracs else 1.0,
        "mean_fragment_fraction": float(np.mean(frag_fracs)) if frag_fracs else 1.0,
        "internal_slice_gaps": float(slice_gaps_total),
        "max_slice_area_jump": float(max_area_jump),
        "min_lv_myo_contact": float(min_lv_myo_contact),
        "myo_mass_rel_diff": float(quant.myo_mass_rel_diff),
        "lv_ef_pct": float(quant.lv_ef_pct),
        "rv_ef_pct": float(quant.rv_ef_pct),
        "lv_ef_invalid": lv_ef_invalid,
        "rv_ef_invalid": rv_ef_invalid,
        "mean_fg_entropy": float(0.5 * (ed_ent + es_ent)),
        "max_fg_entropy": float(max(ed_ent, es_ent)),
        "mean_margin_uncertainty": float(0.5 * (ed_margin + es_margin)),
        "confidence_risk_score": float(max(ed_conf, es_conf)),
        "tta_disagreement_mean": tta_dis_mean,
        "tta_disagreement_max": tta_dis_max,
        "tta_rv_es_disagreement": tta_rv_es,
    }


def evaluate_qc_checks(
    features: dict[str, float],
    thresholds: dict[str, float] | None = None,
) -> list[QualityCheckItem]:
    """Evaluate interpretable pass/warn/fail checks from extracted QC features."""
    cfg = {**DEFAULT_QC_THRESHOLDS, **(thresholds or {})}
    checks: list[QualityCheckItem] = []

    min_vox = features["min_struct_voxels"]
    checks.append(
        QualityCheckItem(
            name="structure_presence",
            value=min_vox,
            threshold="> 0 voxels",
            passed=min_vox > 0.0,
            severity="info" if min_vox > 0.0 else "fail",
            detail="All six ED/ES structures non-empty"
            if min_vox > 0.0
            else "Empty structure mask detected",
        )
    )

    gaps = features["internal_slice_gaps"]
    checks.append(
        QualityCheckItem(
            name="slice_continuity",
            value=gaps,
            threshold=f"< {int(cfg['internal_slice_gaps_fail'])} gaps",
            passed=gaps < cfg["internal_slice_gaps_fail"],
            severity="info" if gaps < cfg["internal_slice_gaps_fail"] else "fail",
            detail="No interior slice dropout"
            if gaps == 0
            else f"{int(gaps)} interior empty slice gap(s)",
        )
    )

    frag = features["max_fragment_fraction"]
    frag_sev = "info"
    if frag >= cfg["spurious_fragment_fail"]:
        frag_sev = "fail"
    elif frag >= cfg["spurious_fragment_warn"]:
        frag_sev = "warn"
    checks.append(
        QualityCheckItem(
            name="component_coherence",
            value=frag,
            threshold=f"< {cfg['spurious_fragment_warn']:.2f}",
            passed=frag < cfg["spurious_fragment_warn"],
            severity=frag_sev,  # type: ignore[arg-type]
            detail=f"Max out-of-component voxel fraction={frag:.3f}",
        )
    )

    contact = features["min_lv_myo_contact"]
    checks.append(
        QualityCheckItem(
            name="lv_myo_containment",
            value=contact,
            threshold=f">= {cfg['lv_myo_contact_min']:.2f}",
            passed=contact >= cfg["lv_myo_contact_min"],
            severity="info" if contact >= cfg["lv_myo_contact_min"] else "fail",
            detail=f"Min mid-slice LV-myocardium rim contact={contact:.3f}",
        )
    )

    mass_diff = features["myo_mass_rel_diff"]
    mass_sev = "info"
    if mass_diff >= cfg["mass_rel_diff_fail"]:
        mass_sev = "fail"
    elif mass_diff >= cfg["mass_rel_diff_warn"]:
        mass_sev = "warn"
    checks.append(
        QualityCheckItem(
            name="ed_es_mass_conservation",
            value=mass_diff,
            threshold=f"< {cfg['mass_rel_diff_warn']:.2f}",
            passed=mass_diff < cfg["mass_rel_diff_warn"],
            severity=mass_sev,  # type: ignore[arg-type]
            detail=f"Relative ED/ES myocardial mass mismatch={mass_diff:.3f}",
        )
    )

    ef_ok = features["lv_ef_invalid"] == 0.0 and features["rv_ef_invalid"] == 0.0
    checks.append(
        QualityCheckItem(
            name="physiological_ef_bounds",
            value=features["lv_ef_pct"],
            threshold="0 < LVEF < 85%, -5 <= RVEF < 85%",
            passed=ef_ok,
            severity="info" if ef_ok else "fail",
            detail=f"LVEF={features['lv_ef_pct']:.1f}%, RVEF={features['rv_ef_pct']:.1f}%",
        )
    )

    tta_max = features["tta_disagreement_max"]
    tta_sev = "info"
    if tta_max >= cfg["tta_disagreement_fail"]:
        tta_sev = "fail"
    elif tta_max >= cfg["tta_disagreement_warn"]:
        tta_sev = "warn"
    checks.append(
        QualityCheckItem(
            name="tta_stability",
            value=tta_max,
            threshold=f"< {cfg['tta_disagreement_warn']:.2f}",
            passed=tta_max < cfg["tta_disagreement_warn"],
            severity=tta_sev,  # type: ignore[arg-type]
            detail=f"Max 4-view dihedral TTA disagreement={tta_max:.3f}",
        )
    )

    return checks
