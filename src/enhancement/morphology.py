"""Multiscale morphological vessel enhancement (black-hat / top-hat)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def morphology_response(
    image: np.ndarray,
    params: dict[str, Any] | None = None,
) -> np.ndarray:
    """Compute normalized multiscale morphological vessel response in [0, 1].

    Uses black-hat (closing - image) when black_ridges=True (dark vessels on
    bright fundus) or top-hat (image - opening) when black_ridges=False.
    """
    if image is None or not isinstance(image, np.ndarray):
        raise ValueError("Input image must be a numpy ndarray.")
    if image.size == 0 or image.ndim != 2:
        raise ValueError(f"Expected non-empty 2D image, got shape {getattr(image, 'shape', None)}.")

    params = params or {}
    kernel_sizes = params.get("kernel_sizes", [5, 9, 13])
    if not kernel_sizes or any(int(k) <= 0 for k in kernel_sizes):
        raise ValueError(f"kernel_sizes must be positive integers, got {kernel_sizes}.")
    black_ridges = bool(params.get("black_ridges", True))

    arr = image.astype(np.float32, copy=True)
    if np.any(~np.isfinite(arr)):
        raise ValueError("Input image contains NaN or Inf.")
    if float(np.max(arr) - np.min(arr)) <= 1e-12:
        return np.zeros(arr.shape, dtype=np.float32)

    if float(np.max(arr)) <= 1.0:
        arr_u8 = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    else:
        arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)

    h, w = arr_u8.shape
    op = cv2.MORPH_BLACKHAT if black_ridges else cv2.MORPH_TOPHAT

    combined = np.zeros((h, w), dtype=np.float32)
    for k in kernel_sizes:
        k_eff = min(int(k), max(3, min(h, w) | 1))
        if k_eff % 2 == 0:
            k_eff = max(3, k_eff - 1)
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_eff, k_eff))
        resp = cv2.morphologyEx(arr_u8, op, se).astype(np.float32)
        combined = np.maximum(combined, resp)

    m_max = float(np.max(combined))
    if m_max <= 1e-12:
        return np.zeros((h, w), dtype=np.float32)
    return np.ascontiguousarray(np.clip(combined / m_max, 0.0, 1.0), dtype=np.float32)
