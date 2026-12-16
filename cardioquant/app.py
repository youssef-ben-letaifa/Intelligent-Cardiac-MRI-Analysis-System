"""Local Streamlit demonstration app for CardioQuant inspection and reporting."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from matplotlib.colors import ListedColormap

from cardioquant.inference import predict_volume
from cardioquant.io import load_nifti_volume
from cardioquant.models import load_monai_bundle_model
from cardioquant.quality_control import CalibratedMAQCModel, score_study_qc
from cardioquant.quantification import compute_study_measurements

MASK_CMAP = ListedColormap(["none", "#ef4444", "#22c55e", "#3b82f6"])


@st.cache_resource
def _load_bundle_cached(bundle_dir: str):
    return load_monai_bundle_model(bundle_dir=Path(bundle_dir))


def main() -> None:
    st.set_page_config(page_title="CardioQuant", layout="wide")
    st.title("CardioQuant: Cardiac MRI Quantification & MA-QC")
    st.caption(
        "Research-use only; not a certified medical device. Evaluates MONAI "
        "ventricular_short_axis_3label v0.3.5 with physical Simpson's quantification "
        "and Measurement-Aware Quality Control."
    )

    with st.sidebar:
        st.header("Configuration")
        bundle_dir = st.text_input("Bundle directory", "artifacts/pretrained")
        mode = st.selectbox("Inference mode", ["tta4", "baseline"], index=0)
        fov_norm = st.checkbox("Reversible 2D FOV normalization", value=False)
        cal_path_str = st.text_input("Calibrator JSON (optional)", "configs/ma_qc_weights.json")

        st.header("Input NIfTI Pair")
        default_ed = Path("examples/synthetic_study/patient_syn_ed.nii.gz")
        default_es = Path("examples/synthetic_study/patient_syn_es.nii.gz")
        ed_path_str = st.text_input("ED NIfTI path", str(default_ed))
        es_path_str = st.text_input("ES NIfTI path", str(default_es))
        ed_upload = st.file_uploader("Or upload ED .nii.gz", type=["gz", "nii"])
        es_upload = st.file_uploader("Or upload ES .nii.gz", type=["gz", "nii"])
        run_btn = st.button("Run Quantification & MA-QC", type="primary")

    if not run_btn:
        st.info("Select an ED/ES short-axis NIfTI pair and click Run Quantification & MA-QC.")
        return

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        if ed_upload is not None:
            ed_p = tmp / "ed_upload.nii.gz"
            ed_p.write_bytes(ed_upload.getvalue())
        else:
            ed_p = Path(ed_path_str)

        if es_upload is not None:
            es_p = tmp / "es_upload.nii.gz"
            es_p.write_bytes(es_upload.getvalue())
        else:
            es_p = Path(es_path_str)

        ed_img, ed_meta = load_nifti_volume(ed_p)
        es_img, es_meta = load_nifti_volume(es_p)
        bundle = _load_bundle_cached(bundle_dir)

        ed_out = predict_volume(
            ed_img, ed_meta, bundle, "interactive_study", "ED", mode=mode, fov_normalize=fov_norm
        )
        es_out = predict_volume(
            es_img, es_meta, bundle, "interactive_study", "ES", mode=mode, fov_normalize=fov_norm
        )
        quant = compute_study_measurements(
            ed_out.mask, es_out.mask, ed_meta.spacing_mm, es_meta.spacing_mm, "interactive_study"
        )

        cal_path = Path(cal_path_str)
        cal = CalibratedMAQCModel.from_json(cal_path) if cal_path.is_file() else None
        qc = score_study_qc(ed_out, es_out, quant, calibrator=cal)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("LV EF (%)", f"{quant.lv_ef_pct:.1f}%")
    c2.metric("LV EDV / ESV (mL)", f"{quant.ed.lv_volume_ml:.1f} / {quant.es.lv_volume_ml:.1f}")
    c3.metric("LV Mass ED / ES (g)", f"{quant.ed.myo_mass_g:.1f} / {quant.es.myo_mass_g:.1f}")
    c4.metric("MA-QC Status", f"{qc.status} ({qc.ma_qc_risk_score:.3f})")

    max_z = ed_img.shape[2] - 1
    slice_idx = st.slider("Short-axis slice index", 0, max_z, max_z // 2)

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
    for ax, title, bg, ov, cmap in [
        (
            axes[0],
            "ED Mask (LV=R, MYO=G, RV=B)",
            ed_img[:, :, slice_idx],
            ed_out.mask[:, :, slice_idx],
            MASK_CMAP,
        ),
        (
            axes[1],
            "ED Entropy",
            ed_img[:, :, slice_idx],
            ed_out.entropy_map[:, :, slice_idx],
            "magma",
        ),
        (axes[2], "ES Mask", es_img[:, :, slice_idx], es_out.mask[:, :, slice_idx], MASK_CMAP),
        (
            axes[3],
            "ES Entropy",
            es_img[:, :, slice_idx],
            es_out.entropy_map[:, :, slice_idx],
            "magma",
        ),
    ]:
        ax.imshow(bg, cmap="gray")
        if cmap is MASK_CMAP:
            ax.imshow(np.ma.masked_where(ov == 0, ov), cmap=cmap, alpha=0.55, vmin=0, vmax=3)
        else:
            ax.imshow(ov, cmap=cmap, alpha=0.65, vmin=0.0, vmax=0.7)
        ax.set_title(title)
        ax.axis("off")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Quality control checks")
    st.dataframe([c.model_dump() for c in qc.checks], use_container_width=True)

    report_json = json.dumps(
        {"quantification": quant.model_dump(), "quality_control": qc.model_dump()},
        indent=2,
    )
    st.download_button(
        "Download JSON Report",
        data=report_json,
        file_name="cardioquant_report.json",
        mime="application/json",
    )


if __name__ == "__main__":
    main()
