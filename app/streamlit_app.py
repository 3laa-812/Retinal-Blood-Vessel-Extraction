"""Streamlit Home Page: Project Overview, Methodology, and Academic Disclaimer."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.ui_helpers import get_available_samples

st.set_page_config(
    page_title="Retinal Blood Vessel Extraction (Classical IP)",
    page_icon="🩺",
    layout="wide",
)

st.title("Retinal Blood Vessel Extraction — Classical Image Processing")
st.info(
    "**Academic Research Prototype:** This application is designed strictly for "
    "academic education and classical image processing research. It is **not** a "
    "medical diagnostic tool."
)

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Project Overview & Constraints")
    st.markdown(
        """
        This project implements an interpretable, end-to-end **classical image processing**
        pipeline for extracting retinal blood vessels from color fundus photographs without
        any Deep Learning (no CNN, U-Net, or transfer learning).

        **Pipeline Stages:**
        1. **Green Channel Extraction:** Selects channel index `1` from RGB fundus images where vessel-to-background contrast is highest.
        2. **Illumination Correction:** Optional Gaussian background subtraction/division or morphological closing.
        3. **Contrast Enhancement:** CLAHE (with Histogram Equalization baseline option).
        4. **Denoising (Optional):** Median, Gaussian, or Bilateral filtering.
        5. **Vessel Enhancement:** Multiscale Frangi Hessian vesselness, Multi-orientation 2D Gaussian Matched Filter, or Multiscale Morphological Black-Hat.
        6. **Segmentation:** Global Otsu, Local Adaptive (Mean/Gaussian), or Double (Hysteresis) Thresholding.
        7. **FOV-Aware Post-processing:** Connected-component filtering, morphological closing/opening, and strict Field-of-View (FOV) masking.
        8. **FOV-Restricted Evaluation:** Independent evaluation computing Sensitivity, Specificity, Precision, F1, Accuracy, Balanced Accuracy, MCC, and ROC-AUC strictly inside the FOV.
        """
    )

with col2:
    st.subheader("Local Dataset Status (DRIVE)")
    train_ids, test_ids = get_available_samples()
    if train_ids or test_ids:
        st.success(
            f"DRIVE dataset detected locally:\n"
            f"- Training samples: **{len(train_ids)}**\n"
            f"- Test samples: **{len(test_ids)}**"
        )
    else:
        st.warning(
            "Local `data/DRIVE/` directory not found. You can still use **uploaded images** "
            "or built-in **Synthetic Retinal Samples** across all pages."
        )
        st.markdown(
            "To use the official DRIVE dataset, download it from "
            "[drive.grand-challenge.org](https://drive.grand-challenge.org/) "
            "and place it under `data/DRIVE/training/` and `data/DRIVE/test/`."
        )

st.divider()
st.subheader("Navigation")
st.markdown(
    """
    Use the sidebar pages to explore:
    - **1 Single Image Analysis:** Run the full pipeline on any uploaded or sample image, inspect every intermediate stage, and view runtime profiling.
    - **2 Dataset Experiments:** Evaluate labeled images inside FOV, inspect per-image metrics + mean ± std + pooled counts, and download CSV/JSON reports.
    - **3 Method Comparison:** Compare Frangi, Matched Filter, and Morphology side-by-side on the same image.
    - **4 Export:** Download binary mask PNG, overlay PNG, metrics CSV, and reproducible config JSON.
    """
)
