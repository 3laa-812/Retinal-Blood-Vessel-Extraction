"""Page 4: Export Masks, Overlays, Metrics CSV, and Reproducible Config JSON."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.ui_helpers import load_sample_or_synthetic
from src.export.exporter import (
    image_to_png_bytes,
    mask_to_png_bytes,
    metrics_to_csv_bytes,
)
from src.pipeline.contracts import PipelineConfig
from src.pipeline.orchestrator import run_pipeline

st.set_page_config(page_title="Export Artifacts", layout="wide")
st.title("Export Results & Reproducible Configuration")

if "latest_result" not in st.session_state:
    st.info(
        "No recent run found in session. Generating a default synthetic baseline run for export."
    )
    sample = load_sample_or_synthetic("Synthetic Demo", "synth_01")
    cfg = PipelineConfig()
    res = run_pipeline(sample.image_rgb, cfg, fov_mask=sample.fov_mask)
    st.session_state["latest_result"] = res
    st.session_state["latest_config"] = cfg
    st.session_state["latest_sample_name"] = sample.sample_id

result = st.session_state["latest_result"]
config = st.session_state["latest_config"]
name = st.session_state.get("latest_sample_name", "retinal_sample")

c1, c2 = st.columns(2)
with c1:
    st.image(result.overlay, caption=f"Overlay ({name})", use_container_width=True)
with c2:
    st.json(config.to_dict())

st.divider()
b1, b2, b3, b4 = st.columns(4)
b1.download_button(
    "Download Binary Mask (PNG)",
    data=mask_to_png_bytes(result.final_mask),
    file_name=f"{name}_mask.png",
    mime="image/png",
)
b2.download_button(
    "Download Overlay (PNG)",
    data=image_to_png_bytes(result.overlay),
    file_name=f"{name}_overlay.png",
    mime="image/png",
)
b3.download_button(
    "Download Config (JSON)",
    data=config.to_json().encode("utf-8"),
    file_name=f"{name}_config.json",
    mime="application/json",
)

metrics_list = st.session_state.get("latest_metrics")
if metrics_list:
    b4.download_button(
        "Download Metrics (CSV)",
        data=metrics_to_csv_bytes(metrics_list),
        file_name=f"{name}_metrics.csv",
        mime="text/csv",
    )
else:
    b4.caption("Run a labeled image or batch experiment to export metrics CSV.")
