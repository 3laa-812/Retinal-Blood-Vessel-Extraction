"""Page 1: Single Image Analysis with stage-by-stage visualization and timing."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.ui_helpers import (
    array_hash,
    build_sidebar_config,
    cached_run_pipeline,
    get_available_samples,
    load_sample_or_synthetic,
)
from src.data.drive_loader import validate_image_array
from src.evaluation.metrics import calculate_metrics
from src.evaluation.skeleton import analyze_skeleton
from src.visualization.overlays import create_error_overlay, create_response_heatmap

st.set_page_config(page_title="Single Image Analysis", layout="wide")
st.title("Single Image Analysis")
st.caption("Academic research prototype — not a medical diagnostic tool.")

config = build_sidebar_config(key_prefix="single")
train_ids, test_ids = get_available_samples()

source_options = ["Upload Image", "Synthetic Demo"]
if train_ids:
    source_options.append("DRIVE Training")
if test_ids:
    source_options.append("DRIVE Test")

source = st.radio("Image Source", source_options, horizontal=True)

image_rgb: np.ndarray | None = None
fov_mask: np.ndarray | None = None
gt_mask: np.ndarray | None = None
sample_name = "uploaded_image"

try:
    if source == "Upload Image":
        uploaded = st.file_uploader(
            "Upload a retinal fundus image (PNG, JPG, TIF)",
            type=["png", "jpg", "jpeg", "tif", "tiff"],
        )
        if uploaded is not None:
            pil_img = Image.open(uploaded)
            image_rgb = validate_image_array(np.asarray(pil_img))
            sample_name = Path(uploaded.name).stem
    elif source == "Synthetic Demo":
        sid = st.selectbox("Synthetic Sample", ["synth_01", "synth_02", "synth_03"])
        sample = load_sample_or_synthetic("Synthetic Demo", sid)
        image_rgb, fov_mask, gt_mask = sample.image_rgb, sample.fov_mask, sample.ground_truth
        sample_name = sample.sample_id
    elif source == "DRIVE Training":
        sid = st.selectbox("DRIVE Training ID", train_ids)
        sample = load_sample_or_synthetic("DRIVE Training", sid)
        image_rgb, fov_mask, gt_mask = sample.image_rgb, sample.fov_mask, sample.ground_truth
        sample_name = f"drive_train_{sid}"
    elif source == "DRIVE Test":
        sid = st.selectbox("DRIVE Test ID", test_ids)
        sample = load_sample_or_synthetic("DRIVE Test", sid)
        image_rgb, fov_mask, gt_mask = sample.image_rgb, sample.fov_mask, sample.ground_truth
        sample_name = f"drive_test_{sid}"

    if image_rgb is None:
        st.info("Please upload an image or select a sample to run the pipeline.")
        st.stop()

    token = f"{array_hash(image_rgb)}_{config.cache_key()}_{array_hash(fov_mask)}"
    result = cached_run_pipeline(image_rgb, config.to_json(), fov_mask, token)
    heatmap = create_response_heatmap(result.response)

    # Save latest result in session_state for the Export page
    st.session_state["latest_result"] = result
    st.session_state["latest_config"] = config
    st.session_state["latest_sample_name"] = sample_name

    st.subheader("Processing Stages")
    r1 = st.columns(4)
    r1[0].image(result.input_rgb, caption="1. Input RGB", use_container_width=True)
    r1[1].image(result.green, caption="2. Green Channel", use_container_width=True)
    r1[2].image(result.illuminated, caption="3. Illumination Corrected", use_container_width=True)
    r1[3].image(result.preprocessed, caption="4. Contrast & Denoise", use_container_width=True)

    r2 = st.columns(4)
    r2[0].image(heatmap, caption="5. Vessel Response Heatmap", use_container_width=True)
    r2[1].image((result.raw_mask.astype(np.uint8) * 255), caption="6. Raw Binary Mask", use_container_width=True)
    r2[2].image((result.final_mask.astype(np.uint8) * 255), caption="7. Final Cleaned Mask", use_container_width=True)
    r2[3].image(result.overlay, caption="8. Vessel Overlay", use_container_width=True)

    st.divider()
    c_time, c_eval = st.columns([1, 1])

    with c_time:
        st.subheader("Stage Runtime (ms)")
        times = result.metadata["stage_times_ms"]
        df_time = pd.DataFrame(
            [{"Stage": k, "Time (ms)": round(v, 2)} for k, v in times.items()]
        )
        st.dataframe(df_time, use_container_width=True, hide_index=True)

        skel_stats = analyze_skeleton(result.final_mask, fov_mask=fov_mask)
        st.caption(
            f"Skeleton stats (8-connected): Length={skel_stats['skeleton_length']} px | "
            f"Endpoints={skel_stats['endpoints']} | Branch points={skel_stats['branch_points']}"
        )

    with c_eval:
        st.subheader("Evaluation (Independent of Inference)")
        if gt_mask is not None:
            metrics = calculate_metrics(
                prediction=result.final_mask,
                ground_truth=gt_mask,
                fov_mask=fov_mask,
                response=result.response,
            )
            st.session_state["latest_metrics"] = [dict(metrics, sample_id=sample_name)]
            m_cols = st.columns(3)
            m_cols[0].metric("F1 Score", f"{metrics['f1']:.4f}")
            m_cols[1].metric("Sensitivity", f"{metrics['sensitivity']:.4f}")
            m_cols[2].metric("Specificity", f"{metrics['specificity']:.4f}")

            m_cols2 = st.columns(3)
            m_cols2[0].metric("Precision", f"{metrics['precision']:.4f}")
            m_cols2[1].metric("MCC", f"{metrics['mcc']:.4f}")
            auc_str = f"{metrics['roc_auc']:.4f}" if metrics["roc_auc"] is not None else "N/A"
            m_cols2[2].metric("ROC-AUC", auc_str)

            err_overlay = create_error_overlay(result.input_rgb, result.final_mask, gt_mask, fov_mask)
            st.image(
                err_overlay,
                caption="Error Overlay inside FOV (Green=TP, Red=FP, Blue=FN)",
                use_container_width=True,
            )
        else:
            st.warning(
                "No Ground Truth available for this image (e.g., DRIVE Test or custom upload). "
                "Showing visual inference results only — quantitative metrics are omitted."
            )

except Exception as exc:
    st.error(f"Unable to process image: {exc}")
