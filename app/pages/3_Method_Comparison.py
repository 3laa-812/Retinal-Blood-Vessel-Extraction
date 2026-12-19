"""Page 3: Side-by-Side Method Comparison (Frangi vs Matched Filter vs Morphology)."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pandas as pd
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
from src.evaluation.metrics import calculate_metrics
from src.pipeline.contracts import PipelineConfig
from src.visualization.overlays import create_response_heatmap

st.set_page_config(page_title="Method Comparison", layout="wide")
st.title("Vessel Enhancement Method Comparison")
st.caption("Compare Frangi, Matched Filter, and Morphology on the same image and preprocessing settings.")

base_config = build_sidebar_config(key_prefix="cmp")
train_ids, _ = get_available_samples()

if train_ids:
    src = st.radio("Sample Source", ["Synthetic Demo", "DRIVE Training"], horizontal=True)
else:
    src = "Synthetic Demo"

if src == "DRIVE Training":
    sid = st.selectbox("DRIVE Training ID", train_ids)
    sample = load_sample_or_synthetic("DRIVE Training", sid)
else:
    sid = st.selectbox("Synthetic Sample", ["synth_01", "synth_02", "synth_03"])
    sample = load_sample_or_synthetic("Synthetic Demo", sid)

methods = [
    ("Frangi Vesselness", "frangi", {"sigmas": [1.0, 2.0, 3.0], "black_ridges": True}),
    ("Matched Filter", "matched_filter", {"num_orientations": 12, "widths": [1.5, 2.0], "length": 9, "black_ridges": True}),
    ("Morphological Black-Hat", "morphology", {"kernel_sizes": [5, 9, 13], "black_ridges": True}),
]

try:
    cols = st.columns(3)
    comparison_rows = []

    for col, (title, m_name, m_params) in zip(cols, methods):
        cfg_dict = copy.deepcopy(base_config.to_dict())
        cfg_dict["enhancement_method"] = m_name
        cfg_dict["enhancement_params"] = m_params
        cfg = PipelineConfig.from_dict(cfg_dict)

        token = f"{array_hash(sample.image_rgb)}_{cfg.cache_key()}_{array_hash(sample.fov_mask)}"
        res = cached_run_pipeline(sample.image_rgb, cfg.to_json(), sample.fov_mask, token)
        heatmap = create_response_heatmap(res.response)

        with col:
            st.subheader(title)
            st.image(heatmap, caption="Response Map", use_container_width=True)
            st.image(res.overlay, caption="Final Overlay", use_container_width=True)
            enh_ms = res.metadata["stage_times_ms"]["enhancement"]
            st.caption(f"Enhancement runtime: {enh_ms:.1f} ms")

        row = {"Method": title, "Enhancement (ms)": round(enh_ms, 2)}
        if sample.ground_truth is not None:
            m = calculate_metrics(res.final_mask, sample.ground_truth, sample.fov_mask, res.response)
            row.update({
                "F1": round(m["f1"], 4),
                "Sensitivity": round(m["sensitivity"], 4),
                "Specificity": round(m["specificity"], 4),
                "Precision": round(m["precision"], 4),
                "ROC-AUC": round(m["roc_auc"], 4) if m["roc_auc"] is not None else None,
            })
        comparison_rows.append(row)

    st.divider()
    st.subheader("Quantitative Comparison Summary")
    st.dataframe(pd.DataFrame(comparison_rows), use_container_width=True, hide_index=True)

except Exception as exc:
    st.error(f"Comparison failed: {exc}")
