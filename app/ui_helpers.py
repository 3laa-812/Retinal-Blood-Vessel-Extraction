"""Shared Streamlit UI helpers (caching, sidebar config builder, safe error display)."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st

# Ensure project root is on sys.path when running via `streamlit run app/streamlit_app.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.drive_loader import (
    discover_drive_samples,
    generate_synthetic_retinal_sample,
    load_drive_sample,
)
from src.pipeline.contracts import DriveSample, PipelineConfig, PipelineResult
from src.pipeline.orchestrator import run_pipeline


def array_hash(arr: np.ndarray | None) -> str:
    """Compute a fast deterministic hash of a numpy array for Streamlit cache keys."""
    if arr is None:
        return "none"
    h = hashlib.sha256()
    h.update(str(arr.shape).encode("utf-8"))
    h.update(str(arr.dtype).encode("utf-8"))
    h.update(arr.tobytes()[:65536])
    return h.hexdigest()[:16]


@st.cache_data(max_entries=16, show_spinner=False)
def cached_run_pipeline(
    image_rgb: np.ndarray,
    config_json: str,
    fov_mask: np.ndarray | None,
    _cache_token: str,
) -> PipelineResult:
    """Run the classical pipeline with bounded Streamlit caching keyed by config + image."""
    cfg = PipelineConfig.from_json(config_json)
    return run_pipeline(image_rgb, cfg, fov_mask=fov_mask)


def build_sidebar_config(key_prefix: str = "main") -> PipelineConfig:
    """Render sidebar controls and return a PipelineConfig."""
    st.sidebar.header("Pipeline Configuration")

    with st.sidebar.expander("1. Illumination Correction", expanded=False):
        illum_method = st.selectbox(
            "Method",
            ["none", "gaussian_subtract", "gaussian_divide", "morphological_closing"],
            index=0,
            key=f"{key_prefix}_illum_method",
        )
        illum_params: dict[str, Any] = {}
        if illum_method in ("gaussian_subtract", "gaussian_divide"):
            illum_params["sigma"] = st.slider(
                "Gaussian Sigma", 5.0, 60.0, 25.0, 1.0, key=f"{key_prefix}_illum_sigma"
            )
        elif illum_method == "morphological_closing":
            illum_params["kernel_size"] = st.slider(
                "Closing Kernel Size (odd)", 11, 61, 35, 2, key=f"{key_prefix}_illum_k"
            )

    with st.sidebar.expander("2. Contrast Enhancement", expanded=True):
        contrast_method = st.selectbox(
            "Method",
            ["clahe", "none", "hist_eq"],
            index=0,
            key=f"{key_prefix}_contrast_method",
        )
        contrast_params: dict[str, Any] = {}
        if contrast_method == "clahe":
            clip = st.slider("CLAHE Clip Limit", 0.5, 6.0, 2.0, 0.25, key=f"{key_prefix}_clahe_clip")
            tile = st.slider("Tile Grid Size", 4, 16, 8, 2, key=f"{key_prefix}_clahe_tile")
            contrast_params = {"clip_limit": clip, "tile_grid_size": [tile, tile]}

    with st.sidebar.expander("3. Denoising (Optional)", expanded=False):
        denoise_method = st.selectbox(
            "Method",
            ["none", "median", "gaussian", "bilateral"],
            index=0,
            key=f"{key_prefix}_denoise_method",
        )
        denoise_params: dict[str, Any] = {}
        if denoise_method == "median":
            denoise_params["ksize"] = st.slider("Median Kernel Size", 3, 9, 3, 2, key=f"{key_prefix}_med_k")
        elif denoise_method == "gaussian":
            denoise_params["sigma"] = st.slider("Gaussian Sigma", 0.3, 2.5, 0.8, 0.1, key=f"{key_prefix}_gauss_s")
        elif denoise_method == "bilateral":
            denoise_params["d"] = st.slider("Diameter (d)", 3, 11, 5, 2, key=f"{key_prefix}_bilat_d")
            denoise_params["sigma_color"] = 25.0
            denoise_params["sigma_space"] = 25.0

    with st.sidebar.expander("4. Vessel Enhancement", expanded=True):
        enh_method = st.selectbox(
            "Method",
            ["frangi", "matched_filter", "morphology"],
            index=0,
            key=f"{key_prefix}_enh_method",
        )
        enh_params: dict[str, Any] = {"black_ridges": True}
        if enh_method == "frangi":
            s_min = st.slider("Sigma Min", 0.5, 3.0, 1.0, 0.5, key=f"{key_prefix}_f_smin")
            s_max = st.slider("Sigma Max", 1.5, 6.0, 3.0, 0.5, key=f"{key_prefix}_f_smax")
            if s_max < s_min:
                s_max = s_min
            sigmas = np.arange(s_min, s_max + 0.01, 1.0).tolist()
            enh_params["sigmas"] = [round(float(s), 2) for s in sigmas]
            enh_params["alpha"] = st.slider("Alpha", 0.1, 1.0, 0.5, 0.1, key=f"{key_prefix}_f_alpha")
            enh_params["beta"] = st.slider("Beta", 0.1, 1.0, 0.5, 0.1, key=f"{key_prefix}_f_beta")
        elif enh_method == "matched_filter":
            enh_params["num_orientations"] = st.slider(
                "Orientations", 6, 24, 12, 2, key=f"{key_prefix}_mf_ang"
            )
            enh_params["length"] = st.slider("Kernel Length", 5, 15, 9, 2, key=f"{key_prefix}_mf_len")
            enh_params["widths"] = [1.5, 2.0]
        elif enh_method == "morphology":
            k_max = st.slider("Max Structuring Element", 7, 21, 13, 2, key=f"{key_prefix}_morph_k")
            enh_params["kernel_sizes"] = [5, 9, k_max] if k_max >= 9 else [5, k_max]

    with st.sidebar.expander("5. Segmentation & Post-processing", expanded=True):
        seg_method = st.selectbox(
            "Thresholding Method",
            ["otsu", "adaptive", "double"],
            index=0,
            key=f"{key_prefix}_seg_method",
        )
        seg_params: dict[str, Any] = {}
        if seg_method == "adaptive":
            seg_params["mode"] = st.selectbox(
                "Adaptive Mode", ["gaussian", "mean"], key=f"{key_prefix}_ad_mode"
            )
            seg_params["block_size"] = st.slider(
                "Block Size (odd)", 5, 51, 15, 2, key=f"{key_prefix}_ad_blk"
            )
            seg_params["c"] = st.slider(
                "Offset C", -0.20, 0.10, -0.05, 0.01, key=f"{key_prefix}_ad_c"
            )
        elif seg_method == "double":
            low = st.slider("Low Threshold", 0.02, 0.50, 0.12, 0.02, key=f"{key_prefix}_dbl_low")
            high = st.slider("High Threshold", 0.05, 0.80, 0.30, 0.02, key=f"{key_prefix}_dbl_high")
            if high < low:
                high = low
            conn = st.selectbox("Connectivity", [8, 4], index=0, key=f"{key_prefix}_dbl_conn")
            seg_params = {"low": low, "high": high, "connectivity": conn}

        min_size = st.slider("Min Component Size (px)", 0, 200, 30, 10, key=f"{key_prefix}_pp_min")
        closing_r = st.slider("Closing Radius", 0, 3, 0, 1, key=f"{key_prefix}_pp_close")
        opening_r = st.slider("Opening Radius", 0, 3, 0, 1, key=f"{key_prefix}_pp_open")
        apply_fov = st.checkbox("Enforce FOV Mask", value=True, key=f"{key_prefix}_fov")

    return PipelineConfig(
        illumination_method=illum_method,
        illumination_params=illum_params,
        contrast_method=contrast_method,
        contrast_params=contrast_params,
        denoise_method=denoise_method,
        denoise_params=denoise_params,
        enhancement_method=enh_method,
        enhancement_params=enh_params,
        segmentation_method=seg_method,
        segmentation_params=seg_params,
        postprocess_params={
            "min_size": min_size,
            "closing_radius": closing_r,
            "opening_radius": opening_r,
        },
        apply_fov_mask=apply_fov,
    )


def get_available_samples(data_dir: str = "data/DRIVE") -> tuple[list[str], list[str]]:
    """Return available DRIVE training and test IDs if dataset is present locally."""
    train_ids = discover_drive_samples(data_dir=data_dir, split="training")
    test_ids = discover_drive_samples(data_dir=data_dir, split="test")
    return train_ids, test_ids


def load_sample_or_synthetic(
    source: str,
    sample_id: str | None = None,
    data_dir: str = "data/DRIVE",
) -> DriveSample:
    """Load a DRIVE sample or generate a synthetic retinal sample."""
    if source == "DRIVE Training" and sample_id:
        return load_drive_sample(sample_id, split="training", data_dir=data_dir)
    if source == "DRIVE Test" and sample_id:
        return load_drive_sample(sample_id, split="test", data_dir=data_dir)
    seed_map = {"synth_01": 42, "synth_02": 101, "synth_03": 202}
    sid = sample_id or "synth_01"
    return generate_synthetic_retinal_sample(sample_id=sid, seed=seed_map.get(sid, 42))
