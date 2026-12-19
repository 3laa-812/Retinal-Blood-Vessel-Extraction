"""Reproducible experiment runner for ablation, method comparison, and FOV-aware evaluation.

Runs on DRIVE validation split if `data/DRIVE/training` is available locally,
or falls back to a deterministic 5-image synthetic retinal benchmark (584x565)
clearly labeled as `synthetic_benchmark` in all outputs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.drive_loader import (
    create_validation_split,
    discover_drive_samples,
    generate_synthetic_retinal_sample,
    load_drive_sample,
)
from src.evaluation.dataset_eval import evaluate_dataset
from src.pipeline.contracts import DriveSample, PipelineConfig
from src.pipeline.orchestrator import run_pipeline
from src.visualization.overlays import create_error_overlay, create_response_heatmap


def load_benchmark_samples() -> tuple[str, list[DriveSample]]:
    train_ids = discover_drive_samples("data/DRIVE", split="training")
    if train_ids:
        split_info = create_validation_split(train_ids, val_ratio=0.25, seed=42)
        val_ids = split_info["val_ids"]
        samples = [load_drive_sample(sid, split="training", data_dir="data/DRIVE") for sid in val_ids]
        return "DRIVE_validation", samples

    samples = [
        generate_synthetic_retinal_sample(
            sample_id=f"synth_{i:02d}", size=(584, 565), seed=40 + i
        )
        for i in range(1, 6)
    ]
    return "synthetic_benchmark", samples


def get_experiment_configs() -> list[tuple[str, PipelineConfig]]:
    return [
        ("E-BASE-FRANGI", PipelineConfig(
            contrast_method="clahe",
            contrast_params={"clip_limit": 2.0, "tile_grid_size": [8, 8]},
            enhancement_method="frangi",
            enhancement_params={"sigmas": [1.0, 2.0, 3.0], "black_ridges": True},
            segmentation_method="otsu",
            postprocess_params={"min_size": 0, "closing_radius": 0, "opening_radius": 0},
        )),
        ("E-ILLUM-GSUB", PipelineConfig(
            illumination_method="gaussian_subtract",
            illumination_params={"sigma": 25.0},
            enhancement_method="frangi",
            segmentation_method="otsu",
            postprocess_params={"min_size": 0, "closing_radius": 0, "opening_radius": 0},
        )),
        ("E-ILLUM-MORPH", PipelineConfig(
            illumination_method="morphological_closing",
            illumination_params={"kernel_size": 35},
            enhancement_method="frangi",
            segmentation_method="otsu",
            postprocess_params={"min_size": 0, "closing_radius": 0, "opening_radius": 0},
        )),
        ("E-DENOISE-MED", PipelineConfig(
            denoise_method="median",
            denoise_params={"ksize": 3},
            enhancement_method="frangi",
            segmentation_method="otsu",
            postprocess_params={"min_size": 0, "closing_radius": 0, "opening_radius": 0},
        )),
        ("E-DENOISE-GAUSS", PipelineConfig(
            denoise_method="gaussian",
            denoise_params={"sigma": 0.8},
            enhancement_method="frangi",
            segmentation_method="otsu",
            postprocess_params={"min_size": 0, "closing_radius": 0, "opening_radius": 0},
        )),
        ("E-ENH-MATCHED", PipelineConfig(
            enhancement_method="matched_filter",
            enhancement_params={"num_orientations": 12, "widths": [1.5, 2.0], "length": 9, "black_ridges": True},
            segmentation_method="otsu",
            postprocess_params={"min_size": 0, "closing_radius": 0, "opening_radius": 0},
        )),
        ("E-ENH-MORPH", PipelineConfig(
            enhancement_method="morphology",
            enhancement_params={"kernel_sizes": [5, 9, 13], "black_ridges": True},
            segmentation_method="otsu",
            postprocess_params={"min_size": 0, "closing_radius": 0, "opening_radius": 0},
        )),
        ("E-SEG-ADAPTIVE", PipelineConfig(
            enhancement_method="frangi",
            segmentation_method="adaptive",
            segmentation_params={"mode": "gaussian", "block_size": 15, "c": -0.05},
            postprocess_params={"min_size": 0, "closing_radius": 0, "opening_radius": 0},
        )),
        ("E-SEG-DOUBLE", PipelineConfig(
            enhancement_method="frangi",
            segmentation_method="double",
            segmentation_params={"low": 0.12, "high": 0.30, "connectivity": 8},
            postprocess_params={"min_size": 0, "closing_radius": 0, "opening_radius": 0},
        )),
        ("E-POST-CLEAN", PipelineConfig(
            enhancement_method="frangi",
            segmentation_method="otsu",
            postprocess_params={"min_size": 30, "closing_radius": 1, "opening_radius": 0},
        )),
    ]


def main() -> None:
    metrics_dir = ROOT_DIR / "reports" / "metrics"
    figures_dir = ROOT_DIR / "reports" / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    dataset_label, samples = load_benchmark_samples()
    print(f"Running experiments on '{dataset_label}' ({len(samples)} images)...")

    rows: list[dict[str, Any]] = []
    full_records: list[dict[str, Any]] = []
    baseline_preds: list[np.ndarray] = []

    for exp_id, cfg in get_experiment_configs():
        preds, gts, fovs, resps, ids, runtimes = [], [], [], [], [], []
        for s in samples:
            res = run_pipeline(s.image_rgb, cfg, fov_mask=s.fov_mask)
            preds.append(res.final_mask)
            resps.append(res.response)
            gts.append(s.ground_truth)
            fovs.append(s.fov_mask)
            ids.append(s.sample_id)
            runtimes.append(res.metadata["stage_times_ms"]["total"])

        if exp_id == "E-BASE-FRANGI":
            baseline_preds = preds

        ev = evaluate_dataset(preds, gts, fovs, responses=resps, sample_ids=ids)
        row = {
            "experiment_id": exp_id,
            "dataset": dataset_label,
            "n_images": ev["n_images"],
            "f1_mean": round(ev["mean"]["f1"], 4),
            "f1_std": round(ev["std"]["f1"], 4),
            "sensitivity_mean": round(ev["mean"]["sensitivity"], 4),
            "specificity_mean": round(ev["mean"]["specificity"], 4),
            "precision_mean": round(ev["mean"]["precision"], 4),
            "accuracy_mean": round(ev["mean"]["accuracy"], 4),
            "roc_auc_mean": round(ev["mean"]["roc_auc"], 4) if ev["mean"]["roc_auc"] is not None else None,
            "runtime_ms_mean": round(float(np.mean(runtimes)), 2),
        }
        rows.append(row)
        full_records.append({
            "experiment_id": exp_id,
            "dataset": dataset_label,
            "config": cfg.to_dict(),
            "evaluation": ev,
            "runtime_ms_mean": row["runtime_ms_mean"],
        })
        print(f"  {exp_id:16s} | F1={row['f1_mean']:.4f}±{row['f1_std']:.4f} | Sens={row['sensitivity_mean']:.4f} | Prec={row['precision_mean']:.4f} | {row['runtime_ms_mean']:.1f}ms")

    # S2: FOV-aware vs Naive (no FOV mask) evaluation on baseline
    naive_ev = evaluate_dataset(
        baseline_preds,
        [s.ground_truth for s in samples],
        [None for _ in samples],
        sample_ids=[s.sample_id for s in samples],
    )
    rows.append({
        "experiment_id": "S2-NAIVE-NO-FOV",
        "dataset": dataset_label,
        "n_images": naive_ev["n_images"],
        "f1_mean": round(naive_ev["mean"]["f1"], 4),
        "f1_std": round(naive_ev["std"]["f1"], 4),
        "sensitivity_mean": round(naive_ev["mean"]["sensitivity"], 4),
        "specificity_mean": round(naive_ev["mean"]["specificity"], 4),
        "precision_mean": round(naive_ev["mean"]["precision"], 4),
        "accuracy_mean": round(naive_ev["mean"]["accuracy"], 4),
        "roc_auc_mean": None,
        "runtime_ms_mean": 0.0,
    })

    df = pd.DataFrame(rows)
    df.to_csv(metrics_dir / "ablation_results.csv", index=False)
    (metrics_dir / "ablation_summary.json").write_text(
        json.dumps(full_records, indent=2, default=str), encoding="utf-8"
    )

    # Generate comparison bar chart
    fig, ax = plt.subplots(figsize=(10, 5))
    plot_df = df[df["experiment_id"] != "S2-NAIVE-NO-FOV"]
    x = np.arange(len(plot_df))
    ax.bar(x, plot_df["f1_mean"], yerr=plot_df["f1_std"], capsize=4, color="#2a9d8f", alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["experiment_id"], rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("F1 Score (inside FOV)")
    ax.set_title(f"Classical Pipeline Ablation & Comparison ({dataset_label})")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(figures_dir / "ablation_comparison.png", dpi=150)
    plt.close(fig)

    # Generate pipeline stages figure on first sample
    s0 = samples[0]
    res0 = run_pipeline(s0.image_rgb, get_experiment_configs()[0][1], fov_mask=s0.fov_mask)
    err0 = create_error_overlay(s0.image_rgb, res0.final_mask, s0.ground_truth, s0.fov_mask)
    heat0 = create_response_heatmap(res0.response)

    fig2, axes = plt.subplots(2, 3, figsize=(12, 8))
    panels = [
        (res0.input_rgb, "Input RGB"),
        (res0.green, "Green Channel"),
        (res0.preprocessed, "CLAHE Preprocessed"),
        (heat0, "Frangi Response"),
        (res0.final_mask.astype(np.uint8) * 255, "Final Mask (Otsu + FOV)"),
        (err0, "TP(Green)/FP(Red)/FN(Blue)"),
    ]
    for ax_i, (img_i, title_i) in zip(axes.ravel(), panels):
        ax_i.imshow(img_i, cmap="gray" if img_i.ndim == 2 else None)
        ax_i.set_title(title_i, fontsize=10)
        ax_i.axis("off")
    fig2.tight_layout()
    fig2.savefig(figures_dir / "pipeline_stages_sample.png", dpi=150)
    plt.close(fig2)
    print("Saved metrics and figures to reports/.")


if __name__ == "__main__":
    main()
