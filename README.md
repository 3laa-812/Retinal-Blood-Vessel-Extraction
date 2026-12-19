# Retinal Blood Vessel Extraction (Classical Image Processing)

Academic project for extracting retinal blood vessels from color fundus images using **Classical Image Processing only** (no Deep Learning, CNN, or U-Net).

> **Disclaimer:** This is an academic research prototype and is **not** a medical diagnostic tool.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## DRIVE Dataset Setup (Optional for Demo, Required for Official Benchmarks)

1. Download the DRIVE dataset from https://drive.grand-challenge.org/
2. Place it under `data/DRIVE/` (ignored by Git):
   ```
   data/DRIVE/
     training/
       images/       # e.g., 21_training.tif
       mask/         # e.g., 21_training_mask.gif
       1st_manual/   # e.g., 21_manual1.gif
     test/
       images/       # e.g., 01_test.tif
       mask/         # e.g., 01_test_mask.gif
   ```
   If `data/DRIVE/` is not present, the Streamlit app and experiment runner provide built-in synthetic retinal samples so you can test and demo immediately.

## Running the Streamlit App

```bash
.venv/bin/streamlit run app/streamlit_app.py
```

## Running Tests & Experiments

```bash
.venv/bin/pytest -v
.venv/bin/python scripts/run_experiments.py
```
