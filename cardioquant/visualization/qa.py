"""Per-case QA slice overlays, uncertainty maps, and failure-case galleries."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from cardioquant.types import InferenceOutput, QualityReport

matplotlib.use("Agg")

MASK_CMAP = ListedColormap(["none", "#ef4444", "#22c55e", "#3b82f6"])


def _select_slice_indices(mask: np.ndarray) -> list[int]:
    """Select apical, mid-ventricular, and basal slice indices."""
    active = np.where(np.any(mask > 0, axis=(0, 1)))[0]
    if len(active) == 0:
        s = mask.shape[2]
        return sorted({0, s // 2, max(0, s - 1)})
    if len(active) <= 3:
        return [int(z) for z in active]
    return [int(active[0]), int(active[len(active) // 2]), int(active[-1])]


def render_study_qa_overlay(
    ed_img: np.ndarray,
    es_img: np.ndarray,
    ed_out: InferenceOutput,
    es_out: InferenceOutput,
    qc_report: QualityReport,
    output_path: Path,
    ed_gt: np.ndarray | None = None,
    es_gt: np.ndarray | None = None,
) -> Path:
    """Save a multi-panel ED/ES QA image showing prediction, entropy, and optional GT."""
    ed_slices = _select_slice_indices(ed_gt if ed_gt is not None else ed_out.mask)
    es_slices = _select_slice_indices(es_gt if es_gt is not None else es_out.mask)

    n_cols = 4 if (ed_gt is not None and es_gt is not None) else 3
    n_rows = 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 7.5), dpi=140)

    panels = [
        ("ED", ed_img, ed_out, ed_gt, ed_slices[len(ed_slices) // 2]),
        ("ES", es_img, es_out, es_gt, es_slices[len(es_slices) // 2]),
    ]
    for r, (phase_name, img, out, gt, z) in enumerate(panels):
        sl_img = img[:, :, z]
        sl_pred = out.mask[:, :, z]
        sl_ent = out.entropy_map[:, :, z]

        axes[r, 0].imshow(sl_img, cmap="gray")
        axes[r, 0].set_title(f"{phase_name} slice {z} MRI")

        axes[r, 1].imshow(sl_img, cmap="gray")
        axes[r, 1].imshow(
            np.ma.masked_where(sl_pred == 0, sl_pred), cmap=MASK_CMAP, alpha=0.55, vmin=0, vmax=3
        )
        axes[r, 1].set_title(f"{phase_name} Prediction (LV=R, MYO=G, RV=B)")

        axes[r, 2].imshow(sl_img, cmap="gray")
        im_ent = axes[r, 2].imshow(sl_ent, cmap="magma", alpha=0.65, vmin=0.0, vmax=0.7)
        axes[r, 2].set_title(f"{phase_name} Entropy (TTA dis={out.tta_disagreement:.3f})")
        fig.colorbar(im_ent, ax=axes[r, 2], fraction=0.046, pad=0.04)

        if gt is not None and n_cols == 4:
            sl_gt = gt[:, :, z]
            axes[r, 3].imshow(sl_img, cmap="gray")
            axes[r, 3].imshow(
                np.ma.masked_where(sl_gt == 0, sl_gt), cmap=MASK_CMAP, alpha=0.55, vmin=0, vmax=3
            )
            axes[r, 3].set_title(f"{phase_name} Ground Truth")

    for ax in axes.ravel():
        ax.axis("off")

    reason_text = "; ".join(qc_report.reasons[:2]) if qc_report.reasons else "all checks passed"
    title = (
        f"{qc_report.patient_id} | QC={qc_report.status} | "
        f"Risk={qc_report.ma_qc_risk_score:.3f} | {reason_text}"
    )
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, bbox_inches="tight")
    plt.close(fig)
    return target


def render_failure_gallery(
    items: list[dict[str, object]],
    output_path: Path,
) -> Path:
    """Render a compact gallery of worst-performing cases with metrics and QC status."""
    if not items:
        raise ValueError("Failure gallery requires at least one item.")
    n = len(items)
    fig, axes = plt.subplots(n, 3, figsize=(11, 3.4 * n), dpi=140)
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for idx, item in enumerate(items):
        img = np.asarray(item["image"])
        pred = np.asarray(item["pred"])
        gt = np.asarray(item["gt"])
        title = str(item["title"])

        axes[idx, 0].imshow(img, cmap="gray")
        axes[idx, 0].set_title(title, fontsize=9)
        axes[idx, 1].imshow(img, cmap="gray")
        axes[idx, 1].imshow(
            np.ma.masked_where(pred == 0, pred), cmap=MASK_CMAP, alpha=0.55, vmin=0, vmax=3
        )
        axes[idx, 1].set_title("Prediction", fontsize=9)
        axes[idx, 2].imshow(img, cmap="gray")
        axes[idx, 2].imshow(
            np.ma.masked_where(gt == 0, gt), cmap=MASK_CMAP, alpha=0.55, vmin=0, vmax=3
        )
        axes[idx, 2].set_title("Ground Truth", fontsize=9)

    for ax in axes.ravel():
        ax.axis("off")

    fig.tight_layout()
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, bbox_inches="tight")
    plt.close(fig)
    return target
