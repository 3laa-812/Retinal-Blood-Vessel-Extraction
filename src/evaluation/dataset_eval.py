"""Dataset-level evaluation with per-image metrics, mean ± std, and pooled counts."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from src.evaluation.metrics import _safe_div, calculate_metrics

METRIC_KEYS = (
    "sensitivity",
    "specificity",
    "precision",
    "f1",
    "accuracy",
    "balanced_accuracy",
    "mcc",
    "roc_auc",
)


def evaluate_dataset(
    predictions: Sequence[np.ndarray],
    ground_truths: Sequence[np.ndarray],
    fov_masks: Sequence[np.ndarray | None],
    responses: Sequence[np.ndarray | None] | None = None,
    sample_ids: Sequence[str] | None = None,
    zero_division: float = 0.0,
) -> dict[str, Any]:
    """Evaluate a sequence of images and aggregate per-image mean ± std and pooled counts."""
    n = len(predictions)
    if n == 0:
        raise ValueError("Cannot evaluate an empty dataset.")
    if len(ground_truths) != n or len(fov_masks) != n:
        raise ValueError("predictions, ground_truths, and fov_masks must have the same length.")
    if responses is not None and len(responses) != n:
        raise ValueError("responses must have the same length as predictions.")
    if sample_ids is not None and len(sample_ids) != n:
        raise ValueError("sample_ids must have the same length as predictions.")

    per_image: list[dict[str, Any]] = []
    for i in range(n):
        resp = responses[i] if responses is not None else None
        m = calculate_metrics(
            prediction=predictions[i],
            ground_truth=ground_truths[i],
            fov_mask=fov_masks[i],
            response=resp,
            zero_division=zero_division,
        )
        m["sample_id"] = str(sample_ids[i]) if sample_ids is not None else f"sample_{i:02d}"
        per_image.append(m)

    mean_metrics: dict[str, float | None] = {}
    std_metrics: dict[str, float | None] = {}
    ddof = 1 if n > 1 else 0
    for k in METRIC_KEYS:
        vals = [row[k] for row in per_image if row[k] is not None]
        if vals:
            mean_metrics[k] = float(np.mean(vals))
            std_metrics[k] = float(np.std(vals, ddof=ddof))
        else:
            mean_metrics[k] = None
            std_metrics[k] = None

    # Pooled confusion counts (distinct from per-image mean)
    tp = int(sum(row["tp"] for row in per_image))
    tn = int(sum(row["tn"] for row in per_image))
    fp = int(sum(row["fp"] for row in per_image))
    fn = int(sum(row["fn"] for row in per_image))

    p_sens = _safe_div(tp, tp + fn, zero_division)
    p_spec = _safe_div(tn, tn + fp, zero_division)
    p_prec = _safe_div(tp, tp + fp, zero_division)
    p_f1 = _safe_div(2.0 * p_prec * p_sens, p_prec + p_sens, zero_division)
    p_acc = _safe_div(tp + tn, tp + tn + fp + fn, zero_division)
    p_bacc = 0.5 * (p_sens + p_spec)
    p_mcc_den = math.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    p_mcc = _safe_div(float(tp * tn - fp * fn), p_mcc_den, zero_division)

    return {
        "n_images": n,
        "per_image": per_image,
        "mean": mean_metrics,
        "std": std_metrics,
        "pooled": {
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "sensitivity": p_sens,
            "specificity": p_spec,
            "precision": p_prec,
            "f1": p_f1,
            "accuracy": p_acc,
            "balanced_accuracy": p_bacc,
            "mcc": p_mcc,
        },
    }
