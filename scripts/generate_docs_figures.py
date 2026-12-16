"""Generate clean, redistributable figures for README.md and report_latex/."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cardioquant.evaluation import compute_agreement_stats, evaluate_qc_methods

matplotlib.use("Agg")


def _load_rust_eval(eval_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    seg = pd.read_csv(eval_dir / "segmentation_metrics.csv")
    st = pd.read_csv(eval_dir / "study_metrics.csv")
    ef = compute_agreement_stats(st["pred_lv_ef_pct"].to_numpy(), st["gt_lv_ef_pct"].to_numpy())
    y = ((st["lv_ef_abs_err"] > 5.0) | (st["min_structure_dice"] < 0.80)).astype(int).to_numpy()
    qc = evaluate_qc_methods(
        y,
        st["lv_ef_abs_err"].to_numpy(),
        st["min_structure_dice"].to_numpy(),
        {
            "cal": st["ma_qc_risk_score"].to_numpy(),
            "rule": st["rule_ma_qc_risk_score"].to_numpy(),
            "conf": st["confidence_risk_score"].to_numpy(),
        },
    )
    qc_map = {r["method"]: float(r["auroc"]) for r in qc}
    return (
        seg,
        st,
        {
            "mean_dice": float(seg["dice"].mean()),
            "hd95": float(seg["hd95_mm"].mean()),
            "ef_mae": float(ef["mae"]),
            "loa_width": float(ef["loa_width"]),
            "auroc_cal": qc_map["cal"],
            "auroc_rule": qc_map["rule"],
            "auroc_conf": qc_map["conf"],
        },
    )


def make_pipeline_progression(out_path: Path) -> None:
    base_st = pd.read_csv("outputs/experiments/test_baseline_study.csv")
    base_seg = pd.read_csv("outputs/experiments/test_baseline_seg.csv")
    base_ef = compute_agreement_stats(
        base_st["pred_lv_ef_pct"].to_numpy(), base_st["gt_lv_ef_pct"].to_numpy()
    )
    _, _, m_tta4 = _load_rust_eval(Path("outputs/rust_eval_tta4_off"))
    _, _, m_auto = _load_rust_eval(Path("outputs/rust_eval_tta4_auto_clean"))
    _, _, m_tta8 = _load_rust_eval(Path("outputs/rust_eval_tta8_auto_clean"))

    labels = [
        "Baseline\n(1-view)",
        "Rust TTA4\n(raw FOV)",
        "Rust TTA4\n+AutoFOV\n+Topo",
        "Rust TTA8\n+AutoFOV\n+Topo",
    ]
    dices = [
        float(base_seg["dice"].mean()),
        m_tta4["mean_dice"],
        m_auto["mean_dice"],
        m_tta8["mean_dice"],
    ]
    ef_maes = [float(base_ef["mae"]), m_tta4["ef_mae"], m_auto["ef_mae"], m_tta8["ef_mae"]]
    aurocs_cal = [np.nan, m_tta4["auroc_cal"], m_auto["auroc_cal"], m_tta8["auroc_cal"]]
    aurocs_rule = [np.nan, m_tta4["auroc_rule"], m_auto["auroc_rule"], m_tta8["auroc_rule"]]
    aurocs_conf = [np.nan, m_tta4["auroc_conf"], m_auto["auroc_conf"], m_tta8["auroc_conf"]]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), dpi=170)
    x = np.arange(len(labels))

    bars0 = axes[0].bar(x, dices, color=["#64748b", "#38bdf8", "#0284c7", "#0f766e"], width=0.58)
    axes[0].set_ylim(0.86, 0.90)
    axes[0].set_title("Mean 3D Dice (ACDC test, n=50)")
    axes[0].set_ylabel("Dice")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)
    for b, v in zip(bars0, dices, strict=True):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.0008, f"{v:.4f}", ha="center", fontsize=8)

    bars1 = axes[1].bar(x, ef_maes, color=["#64748b", "#f59e0b", "#16a34a", "#0d9488"], width=0.58)
    axes[1].set_ylim(5.5, 7.6)
    axes[1].set_title("LV Ejection Fraction MAE (%)")
    axes[1].set_ylabel("MAE (% points, lower is better)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)
    for b, v in zip(bars1, ef_maes, strict=True):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f}%", ha="center", fontsize=8)

    w = 0.24
    x3 = np.arange(1, 4)
    axes[2].bar(x3 - w, aurocs_cal[1:], width=w, color="#dc2626", label="MA-QC (dev-calibrated)")
    axes[2].bar(x3, aurocs_rule[1:], width=w, color="#2563eb", label="MA-QC (zero-shot rules)")
    axes[2].bar(x3 + w, aurocs_conf[1:], width=w, color="#64748b", label="Softmax confidence")
    axes[2].set_ylim(0.70, 0.92)
    axes[2].set_title("Failure Detection AUROC")
    axes[2].set_ylabel("AUROC")
    axes[2].set_xticks(x3)
    axes[2].set_xticklabels(labels[1:], fontsize=8)
    axes[2].legend(fontsize=7.5, loc="upper left")
    axes[2].grid(axis="y", alpha=0.25)
    for idx, xi in enumerate(x3):
        axes[2].text(
            xi - w,
            aurocs_cal[1 + idx] + 0.004,
            f"{aurocs_cal[1 + idx]:.3f}",
            ha="center",
            fontsize=7,
        )
        axes[2].text(
            xi, aurocs_rule[1 + idx] + 0.004, f"{aurocs_rule[1 + idx]:.3f}", ha="center", fontsize=7
        )

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_subgroup_and_fov(out_path: Path) -> None:
    seg, _, _ = _load_rust_eval(Path("outputs/rust_eval_tta8_auto_clean"))
    ov = pd.read_csv("paper/generated/ablation_oversized_per_patient.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), dpi=170)
    groups = sorted(seg["group"].unique())
    structs = [
        ("lv_pool", "LV Pool", "#ef4444"),
        ("myocardium", "Myocardium", "#22c55e"),
        ("rv_pool", "RV Pool", "#3b82f6"),
    ]
    gx = np.arange(len(groups))
    bw = 0.25
    for idx, (st, lbl, col) in enumerate(structs):
        vals = [
            float(seg[(seg["group"] == g) & (seg["structure"] == st)]["dice"].mean())
            for g in groups
        ]
        axes[0].bar(gx + (idx - 1) * bw, vals, width=bw, color=col, label=lbl, alpha=0.88)
    axes[0].set_xticks(gx)
    axes[0].set_xticklabels(groups)
    axes[0].set_ylim(0.70, 1.02)
    axes[0].set_ylabel("Mean 3D Dice")
    axes[0].set_title("Rust TTA8 + AutoFOV + Topo: Subgroup Dice (n=50)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    ox = np.arange(len(ov))
    obw = 0.34
    axes[1].bar(ox - obw / 2, ov["raw_dice"], width=obw, color="#94a3b8", label="Raw SliceInferer")
    axes[1].bar(
        ox + obw / 2,
        ov["fov_dice"],
        width=obw,
        color="#0284c7",
        label="Reversible 2D FOV Norm (1.5 mm)",
    )
    axes[1].set_xticks(ox)
    axes[1].set_xticklabels(ov["patient_id"], fontsize=8.5, rotation=15)
    axes[1].set_ylim(0.45, 1.00)
    axes[1].set_ylabel("Mean Dice")
    axes[1].set_title("Oversized (>256 px) FOV Ablation (all 6 ACDC cases)")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].text(
        1 + obw / 2,
        float(ov.loc[ov["patient_id"] == "patient057", "fov_dice"].iloc[0]) + 0.015,
        "+0.312",
        ha="center",
        fontsize=8,
        fontweight="bold",
        color="#0369a1",
    )

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_bland_altman(out_path: Path) -> None:
    _, st, _ = _load_rust_eval(Path("outputs/rust_eval_tta4_auto_clean"))
    pred = st["pred_lv_ef_pct"].to_numpy(dtype=float)
    gt = st["gt_lv_ef_pct"].to_numpy(dtype=float)
    mean_ef = 0.5 * (pred + gt)
    diff = pred - gt
    all_s = compute_agreement_stats(pred, gt)
    pass_m = st["qc_status"].str.upper() == "PASS"
    pass_s = compute_agreement_stats(pred[pass_m], gt[pass_m])

    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=170)
    for label, col in [("PASS", "#16a34a"), ("REVIEW", "#d97706"), ("REJECT", "#dc2626")]:
        m = st["qc_status"].str.upper() == label
        if m.any():
            ax.scatter(
                mean_ef[m], diff[m], c=col, label=f"{label} (n={int(m.sum())})", alpha=0.85, s=46
            )
    ax.axhline(
        all_s["bias"], color="#334155", linewidth=1.4, label=f"All bias ({all_s['bias']:+.2f}%)"
    )
    ax.axhline(
        all_s["loa_upper"],
        color="#334155",
        linestyle="--",
        linewidth=1.1,
        label=f"All 95% LoA [{all_s['loa_lower']:+.1f}, {all_s['loa_upper']:+.1f}]%",
    )
    ax.axhline(all_s["loa_lower"], color="#334155", linestyle="--", linewidth=1.1)
    if pass_m.sum() >= 2:
        ax.axhline(
            pass_s["loa_upper"],
            color="#16a34a",
            linestyle=":",
            linewidth=1.4,
            label=f"PASS 95% LoA [{pass_s['loa_lower']:+.1f}, {pass_s['loa_upper']:+.1f}]%",
        )
        ax.axhline(pass_s["loa_lower"], color="#16a34a", linestyle=":", linewidth=1.4)
    ax.set_xlabel("Mean of Predicted and Ground-Truth LV EF (%)")
    ax.set_ylabel("Predicted - Ground-Truth LV EF (%)")
    ax.set_title("Bland-Altman LV EF Agreement (Rust TTA4 + AutoFOV + Topo, n=50)")
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_cine4d_curve(out_path: Path) -> None:
    c4 = json.loads(
        Path("outputs/report4d_patient101/patient101_4d_report.json").read_text(encoding="utf-8")
    )
    frames = np.arange(1, c4["num_frames"] + 1)
    lv = np.array(c4["lv_volumes_ml"])
    rv = np.array(c4["rv_volumes_ml"])
    lvm = np.array(c4["myo_masses_g"])

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3), dpi=170)
    axes[0].plot(
        frames, lv, "-o", markersize=3.5, color="#ef4444", linewidth=2.0, label="LV Blood Pool (mL)"
    )
    axes[0].plot(
        frames, rv, "-s", markersize=3.2, color="#3b82f6", linewidth=1.8, label="RV Blood Pool (mL)"
    )
    axes[0].axvline(
        c4["ed_frame_auto"],
        color="#16a34a",
        linestyle="--",
        linewidth=1.2,
        label=f"Auto ED (F{c4['ed_frame_auto']})",
    )
    axes[0].axvline(
        c4["es_frame_auto"],
        color="#dc2626",
        linestyle=":",
        linewidth=1.3,
        label=f"Auto ES (F{c4['es_frame_auto']})",
    )
    axes[0].set_xlabel("Cardiac Cine Frame")
    axes[0].set_ylabel("Volume (mL)")
    axes[0].set_title(
        f"4D Full-Cycle Ventricular Curves ({c4['patient_id']}, LVEF={c4['lv_ef_pct']:.1f}%)"
    )
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    axes[1].plot(
        frames,
        lvm,
        "-^",
        markersize=3.5,
        color="#22c55e",
        linewidth=2.0,
        label="LV Myocardial Mass (g)",
    )
    axes[1].axhline(
        c4["myo_mass_mean_g"],
        color="#15803d",
        linestyle="--",
        linewidth=1.2,
        label=f"Mean={c4['myo_mass_mean_g']:.1f}g (CV={c4['myo_mass_cv_pct']:.2f}%)",
    )
    axes[1].set_ylim(min(lvm) * 0.85, max(lvm) * 1.15)
    axes[1].set_xlabel("Cardiac Cine Frame")
    axes[1].set_ylabel("Myocardial Mass (g)")
    axes[1].set_title("Cross-Cycle Myocardial Mass Conservation V(t)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_synthetic_qa_preview(out_path: Path) -> None:
    raw = plt.imread("outputs/report_study_001/study_001_qa_overlay.png")
    h_tot, w_tot = raw.shape[:2]
    h, w = h_tot // 2, w_tot // 3
    fig, axes = plt.subplots(2, 3, figsize=(9.5, 6.2), dpi=170)
    col_titles = [
        "Raw Short-Axis Phantom",
        "Mask Overlay (LV=R, MYO=G, RV=B)",
        "Normalized Entropy Map",
    ]
    row_labels = ["ED Phase", "ES Phase"]
    for r in range(2):
        for c in range(3):
            patch = raw[r * h : (r + 1) * h, c * w : (c + 1) * w]
            axes[r, c].imshow(patch)
            if r == 0:
                axes[r, c].set_title(col_titles[c], fontsize=9.5, fontweight="bold")
            if c == 0:
                axes[r, c].set_ylabel(row_labels[r], fontsize=9.5, fontweight="bold")
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
    fig.suptitle(
        "CardioQuant-RS Synthetic Phantom QA Output (LVEF = 52.5%, EDV = 98.5 mL, ESV = 46.8 mL)",
        fontsize=10.5,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    docs_img = Path("docs/images")
    latex_fig = Path("report_latex/figures")
    docs_img.mkdir(parents=True, exist_ok=True)
    latex_fig.mkdir(parents=True, exist_ok=True)

    make_pipeline_progression(docs_img / "pipeline_progression.png")
    make_subgroup_and_fov(docs_img / "subgroup_and_fov.png")
    make_bland_altman(docs_img / "bland_altman_maqc.png")
    make_cine4d_curve(docs_img / "cine4d_patient101_curve.png")
    make_synthetic_qa_preview(docs_img / "synthetic_qa_overlay.png")
    shutil.copy2(
        "paper/generated/fig3_risk_coverage.png", docs_img / "risk_coverage_comparison.png"
    )

    for p in docs_img.glob("*.png"):
        shutil.copy2(p, latex_fig / p.name)
    for extra in [
        "paper/generated/fig1_subgroup_dice.png",
        "paper/generated/fig2_bland_altman.png",
        "paper/generated/fig4_failure_gallery.png",
    ]:
        if Path(extra).is_file():
            shutil.copy2(extra, latex_fig / Path(extra).name)
    print("Generated all docs/images/ and report_latex/figures/ assets.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
