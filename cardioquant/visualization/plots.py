"""Publication-ready matplotlib figures generated strictly from saved CSV/JSON."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cardioquant.evaluation.clinical import compute_agreement_stats

matplotlib.use("Agg")


def plot_subgroup_dice(seg_df: pd.DataFrame, output_path: Path) -> Path:
    """Plot Dice distributions by phase (ED/ES), structure, and pathology group."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=160, sharey=True)

    structures = ["lv_pool", "myocardium", "rv_pool"]
    labels = ["LV Pool", "Myocardium", "RV Pool"]
    colors = ["#ef4444", "#22c55e", "#3b82f6"]

    # Panel A: ED vs ES across structures
    x = np.arange(len(structures))
    width = 0.34
    for offset, phase, hatch in [(-width / 2, "ED", ""), (width / 2, "ES", "//")]:
        means = []
        stds = []
        for st in structures:
            vals = seg_df[(seg_df["phase"] == phase) & (seg_df["structure"] == st)]["dice"]
            means.append(float(vals.mean()))
            stds.append(float(vals.std()))
        axes[0].bar(
            x + offset,
            means,
            width=width,
            yerr=stds,
            capsize=3,
            label=phase,
            color="#475569" if phase == "ED" else "#cbd5e1",
            edgecolor="#0f172a",
            hatch=hatch,
        )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_ylabel("Dice Similarity Coefficient")
    axes[0].set_title("Phase asymmetry (ED vs ES)")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    # Panel B: By pathology group per structure
    groups = sorted(seg_df["group"].unique())
    gx = np.arange(len(groups))
    bw = 0.25
    for idx, (st, lbl, col) in enumerate(zip(structures, labels, colors, strict=True)):
        g_means = [
            float(seg_df[(seg_df["group"] == g) & (seg_df["structure"] == st)]["dice"].mean())
            for g in groups
        ]
        axes[1].bar(gx + (idx - 1) * bw, g_means, width=bw, label=lbl, color=col, alpha=0.85)
    axes[1].set_xticks(gx)
    axes[1].set_xticklabels(groups)
    axes[1].set_title("Pathology subgroup mean Dice")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, bbox_inches="tight")
    plt.close(fig)
    return target


def plot_bland_altman(
    studies_df: pd.DataFrame,
    qc_col: str,
    output_path: Path,
) -> Path:
    """Plot Bland-Altman LV EF agreement colored by MA-QC status (PASS/REVIEW/REJECT)."""
    pred = studies_df["pred_lv_ef_pct"].to_numpy(dtype=float)
    gt = studies_df["gt_lv_ef_pct"].to_numpy(dtype=float)
    mean_ef = 0.5 * (pred + gt)
    diff = pred - gt

    all_stats = compute_agreement_stats(pred, gt)
    pass_mask = studies_df[qc_col] == "PASS"
    pass_stats = compute_agreement_stats(pred[pass_mask], gt[pass_mask])

    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=160)
    palette = {"PASS": "#16a34a", "REVIEW": "#d97706", "REJECT": "#dc2626"}
    for status, col in palette.items():
        m = studies_df[qc_col] == status
        if m.any():
            ax.scatter(
                mean_ef[m], diff[m], c=col, label=f"{status} (n={int(m.sum())})", alpha=0.8, s=42
            )

    ax.axhline(
        all_stats["bias"],
        color="#334155",
        linestyle="-",
        linewidth=1.4,
        label=f"All bias ({all_stats['bias']:+.2f}%)",
    )
    ax.axhline(
        all_stats["loa_upper"],
        color="#334155",
        linestyle="--",
        linewidth=1.1,
        label=f"All LoA [{all_stats['loa_lower']:+.1f}, {all_stats['loa_upper']:+.1f}]%",
    )
    ax.axhline(all_stats["loa_lower"], color="#334155", linestyle="--", linewidth=1.1)

    if pass_mask.sum() >= 2:
        ax.axhline(
            pass_stats["loa_upper"],
            color="#16a34a",
            linestyle=":",
            linewidth=1.3,
            label=f"PASS LoA [{pass_stats['loa_lower']:+.1f}, {pass_stats['loa_upper']:+.1f}]%",
        )
        ax.axhline(pass_stats["loa_lower"], color="#16a34a", linestyle=":", linewidth=1.3)

    ax.set_xlabel("Mean of Predicted and Ground-Truth LV EF (%)")
    ax.set_ylabel("Predicted - Ground-Truth LV EF (%)")
    ax.set_title("Bland-Altman Agreement for LV Ejection Fraction")
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, bbox_inches="tight")
    plt.close(fig)
    return target


def plot_risk_coverage(
    rc_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Plot selective LV EF MAE vs coverage comparing MA-QC against softmax confidence."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=160)

    style_map = {
        "calibrated_ma_qc": ("#dc2626", "-o", "MA-QC (dev-calibrated)"),
        "rule_ma_qc": ("#2563eb", "--s", "MA-QC (zero-shot rules)"),
        "confidence_baseline": ("#64748b", ":^", "Softmax confidence baseline"),
    }

    for method, (col, fmt, lbl) in style_map.items():
        sub = rc_df[rc_df["method"] == method].sort_values("coverage", ascending=False)
        if sub.empty:
            continue
        axes[0].plot(
            sub["coverage"] * 100.0, sub["lv_ef_mae"], fmt, color=col, label=lbl, linewidth=1.8
        )
        axes[1].plot(
            sub["coverage"] * 100.0,
            sub["lv_ef_loa_width"],
            fmt,
            color=col,
            label=lbl,
            linewidth=1.8,
        )

    for ax, ylabel, title in [
        (axes[0], "Accepted-Set LV EF MAE (%)", "Selective Risk-Coverage: EF MAE"),
        (axes[1], "Bland-Altman 95% LoA Width (%)", "Selective Risk-Coverage: LoA Width"),
    ]:
        ax.invert_xaxis()
        ax.set_xlabel("Coverage (% of studies retained)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    fig.tight_layout()
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, bbox_inches="tight")
    plt.close(fig)
    return target
