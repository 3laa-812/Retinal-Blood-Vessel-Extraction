"""Page 2: Dataset Experiments (Batch evaluation with per-image + mean ± std)."""

from __future__ import annotations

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
from src.evaluation.dataset_eval import evaluate_dataset
from src.export.exporter import metrics_to_csv_bytes, metrics_to_json_bytes

st.set_page_config(page_title="Dataset Experiments", layout="wide")
st.title("Dataset Experiments")
st.caption("Evaluate labeled validation/training images strictly inside FOV.")

config = build_sidebar_config(key_prefix="batch")
train_ids, test_ids = get_available_samples()

dataset_choices = ["Synthetic Benchmark (3 samples)"]
if train_ids:
    dataset_choices.append("DRIVE Training (Labeled)")
if test_ids:
    dataset_choices.append("DRIVE Test (Visual Only — No Public GT)")

dataset_choice = st.selectbox("Select Dataset Split", dataset_choices)

if dataset_choice.startswith("DRIVE Test"):
    st.warning(
        "DRIVE Test split does not have public Ground Truth in standard distributions. "
        "Quantitative metrics will not be computed or fabricated; only visual outputs can be inspected."
    )

if st.button("Run Batch Experiment", type="primary"):
    try:
        samples = []
        if dataset_choice.startswith("Synthetic"):
            for sid in ["synth_01", "synth_02", "synth_03"]:
                samples.append(load_sample_or_synthetic("Synthetic Demo", sid))
        elif dataset_choice.startswith("DRIVE Training"):
            for sid in train_ids:
                samples.append(load_sample_or_synthetic("DRIVE Training", sid))
        else:
            for sid in test_ids[:5]:
                samples.append(load_sample_or_synthetic("DRIVE Test", sid))

        progress = st.progress(0.0, text="Running pipeline...")
        predictions, gts, fovs, responses, ids = [], [], [], [], []

        for idx, s in enumerate(samples):
            token = f"{array_hash(s.image_rgb)}_{config.cache_key()}_{array_hash(s.fov_mask)}"
            res = cached_run_pipeline(s.image_rgb, config.to_json(), s.fov_mask, token)
            predictions.append(res.final_mask)
            responses.append(res.response)
            fovs.append(s.fov_mask)
            gts.append(s.ground_truth)
            ids.append(s.sample_id)
            progress.progress((idx + 1) / len(samples), text=f"Processed {s.sample_id}")

        progress.empty()

        has_gt = all(g is not None for g in gts)
        if not has_gt:
            st.warning("Ground Truth missing for one or more samples. Showing visual previews only.")
            cols = st.columns(min(3, len(samples)))
            for i, s in enumerate(samples[:3]):
                token = f"{array_hash(s.image_rgb)}_{config.cache_key()}_{array_hash(s.fov_mask)}"
                res = cached_run_pipeline(s.image_rgb, config.to_json(), s.fov_mask, token)
                cols[i].image(res.overlay, caption=f"Sample {s.sample_id}", use_container_width=True)
        else:
            summary = evaluate_dataset(
                predictions=predictions,
                ground_truths=gts,
                fov_masks=fovs,
                responses=responses,
                sample_ids=ids,
            )
            st.session_state["latest_metrics"] = summary["per_image"]

            st.subheader(f"Aggregate Results across {summary['n_images']} Images (Mean ± Std)")
            mean_m = summary["mean"]
            std_m = summary["std"]
            m_cols = st.columns(5)
            for idx_m, (label, key) in enumerate(
                [
                    ("F1 Score", "f1"),
                    ("Sensitivity", "sensitivity"),
                    ("Specificity", "specificity"),
                    ("Precision", "precision"),
                    ("ROC-AUC", "roc_auc"),
                ]
            ):
                mv, sv = mean_m[key], std_m[key]
                val_str = f"{mv:.4f} ± {sv:.4f}" if mv is not None else "N/A"
                m_cols[idx_m].metric(label, val_str)

            st.subheader("Per-Image Metrics (Inside FOV)")
            df = pd.DataFrame(summary["per_image"])
            display_cols = [
                "sample_id", "sensitivity", "specificity", "precision", "f1",
                "accuracy", "balanced_accuracy", "mcc", "roc_auc", "tp", "fp", "fn", "tn"
            ]
            st.dataframe(df[display_cols], use_container_width=True, hide_index=True)

            with st.expander("Pooled Confusion Counts (Distinct from Per-Image Mean)"):
                st.json(summary["pooled"])

            dl1, dl2 = st.columns(2)
            dl1.download_button(
                "Download Per-Image Metrics (CSV)",
                data=metrics_to_csv_bytes(summary["per_image"]),
                file_name="dataset_metrics.csv",
                mime="text/csv",
            )
            dl2.download_button(
                "Download Full Summary (JSON)",
                data=metrics_to_json_bytes(summary),
                file_name="dataset_summary.json",
                mime="application/json",
            )
    except Exception as exc:
        st.error(f"Batch experiment failed: {exc}")
