"""FOV-aware pixel-level evaluation metrics for retinal vessel segmentation.

Zero-division policy:
    When a denominator (TP+FN, TN+FP, TP+FP, or MCC denominator) is 0, the
    corresponding metric returns `zero_division` (default 0.0), never NaN.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score


def _to_bool_mask(arr: np.ndarray, name: str) -> np.ndarray:
    if arr is None or not isinstance(arr, np.ndarray):
        raise ValueError(f"{name} must be a numpy ndarray.")
    if arr.size == 0 or arr.ndim != 2:
        raise ValueError(f"{name} must be a non-empty 2D array, got shape {getattr(arr, 'shape', None)}.")
    if arr.dtype == bool:
        return arr.copy()
    if np.issubdtype(arr.dtype, np.floating):
        if np.any(~np.isfinite(arr)):
            raise ValueError(f"{name} contains NaN or Inf.")
        return arr > 0.5
    max_v = int(np.max(arr))
    if max_v > 1:
        return arr > 127
    return arr > 0


def _safe_div(num: float, den: float, zero_division: float = 0.0) -> float:
    return float(num / den) if den > 0 else float(zero_division)


def calculate_metrics(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    fov_mask: np.ndarray | None = None,
    response: np.ndarray | None = None,
    zero_division: float = 0.0,
) -> dict[str, Any]:
    """Compute FOV-restricted segmentation metrics.

    Args:
        prediction: Binary vessel prediction (H, W).
        ground_truth: Binary vessel ground truth (H, W).
        fov_mask: Optional boolean FOV mask (H, W). If provided, pixels outside
            FOV are strictly excluded from TP, TN, FP, FN, and ROC-AUC.
        response: Optional continuous [0, 1] response map for ROC-AUC.
        zero_division: Value returned when a metric denominator is zero.
    """
    pred = _to_bool_mask(prediction, "prediction")
    gt = _to_bool_mask(ground_truth, "ground_truth")

    if pred.shape != gt.shape:
        raise ValueError(
            f"Shape mismatch: prediction {pred.shape} vs ground_truth {gt.shape}."
        )

    if fov_mask is not None:
        fov = _to_bool_mask(fov_mask, "fov_mask")
        if fov.shape != pred.shape:
            raise ValueError(
                f"Shape mismatch: fov_mask {fov.shape} vs prediction {pred.shape}."
            )
    else:
        fov = np.ones(pred.shape, dtype=bool)

    if not np.any(fov):
        raise ValueError("FOV mask contains zero active pixels.")

    pred_f = pred[fov]
    gt_f = gt[fov]

    tp = int(np.sum(pred_f & gt_f))
    tn = int(np.sum((~pred_f) & (~gt_f)))
    fp = int(np.sum(pred_f & (~gt_f)))
    fn = int(np.sum((~pred_f) & gt_f))

    sensitivity = _safe_div(tp, tp + fn, zero_division)
    specificity = _safe_div(tn, tn + fp, zero_division)
    precision = _safe_div(tp, tp + fp, zero_division)
    f1 = _safe_div(2.0 * precision * sensitivity, precision + sensitivity, zero_division)
    accuracy = _safe_div(tp + tn, tp + tn + fp + fn, zero_division)
    balanced_accuracy = 0.5 * (sensitivity + specificity)

    mcc_den = math.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = _safe_div(float(tp * tn - fp * fn), mcc_den, zero_division)

    roc_auc: float | None = None
    if response is not None:
        if response.shape != pred.shape:
            raise ValueError(
                f"Shape mismatch: response {response.shape} vs prediction {pred.shape}."
            )
        resp_f = response.astype(np.float64)[fov]
        if np.any(~np.isfinite(resp_f)):
            raise ValueError("response contains NaN or Inf inside FOV.")
        unique_gt = np.unique(gt_f)
        if unique_gt.size == 2:
            roc_auc = float(roc_auc_score(gt_f.astype(np.uint8), resp_f))

    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "fov_pixels": int(np.sum(fov)),
        "sensitivity": sensitivity,
        "recall": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "f1": f1,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "mcc": mcc,
        "roc_auc": roc_auc,
    }


def evaluate_segmentation(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    fov_mask: np.ndarray | None = None,
    response: np.ndarray | None = None,
    zero_division: float = 0.0,
) -> dict[str, Any]:
    """Alias for calculate_metrics matching the Master Plan API contract."""
    return calculate_metrics(
        prediction=prediction,
        ground_truth=ground_truth,
        fov_mask=fov_mask,
        response=response,
        zero_division=zero_division,
    )
