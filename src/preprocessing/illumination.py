"""Illumination correction for retinal fundus green-channel images."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def _to_float32(gray: np.ndarray) -> np.ndarray:
    if gray is None or not isinstance(gray, np.ndarray):
        raise ValueError("Input gray image must be a numpy ndarray.")
    if gray.size == 0 or gray.ndim != 2:
        raise ValueError(f"Expected non-empty 2D grayscale image, got shape {getattr(gray, 'shape', None)}.")
    arr = gray.astype(np.float32, copy=True)
    if np.any(~np.isfinite(arr)):
        raise ValueError("Input image contains NaN or Inf.")
    return arr


def _safe_to_uint8(arr: np.ndarray) -> np.ndarray:
    min_v = float(np.min(arr))
    max_v = float(np.max(arr))
    if max_v - min_v < 1e-8:
        return np.clip(np.round(arr), 0, 255).astype(np.uint8)
    # Preserve local contrast without harsh clipping by mapping [p0.5, p99.5] or [min, max]
    if min_v < 0.0 or max_v > 255.0:
        scaled = (arr - min_v) / (max_v - min_v) * 255.0
        return np.clip(np.round(scaled), 0, 255).astype(np.uint8)
    return np.clip(np.round(arr), 0, 255).astype(np.uint8)


def correct_illumination(
    gray: np.ndarray,
    method: str = "none",
    params: dict[str, Any] | None = None,
) -> np.ndarray:
    """Correct uneven illumination on a 2D grayscale retinal image.

    Methods:
        - 'none': Return a uint8 copy unchanged.
        - 'gaussian_subtract': Additive background removal: I_corr = I - G_sigma(I) + mean(G_sigma(I)).
        - 'gaussian_divide': Multiplicative background removal: I_corr = (I / max(G_sigma(I), eps)) * mean(G_sigma(I)).
        - 'morphological_closing': Estimate bright background via morphological closing
          with a structuring element larger than vessel width, then subtract and re-center.
    """
    params = params or {}
    arr = _to_float32(gray)
    h, w = arr.shape

    if method == "none":
        return np.clip(np.round(arr), 0, 255).astype(np.uint8)

    if method in ("gaussian_subtract", "gaussian_divide"):
        sigma = float(params.get("sigma", 25.0))
        if sigma <= 0:
            raise ValueError(f"Gaussian illumination sigma must be > 0, got {sigma}.")
        # Adapt sigma for very small images so kernel doesn't degenerate
        effective_sigma = min(sigma, max(1.0, min(h, w) / 2.0))
        background = cv2.GaussianBlur(arr, ksize=(0, 0), sigmaX=effective_sigma, sigmaY=effective_sigma)
        bg_mean = float(np.mean(background))
        if method == "gaussian_subtract":
            corrected = arr - background + bg_mean
        else:
            denom = np.maximum(background, 1.0)
            corrected = (arr / denom) * bg_mean
        return _safe_to_uint8(corrected)

    if method in ("morphological_closing", "morphological_tophat"):
        ksize = int(params.get("kernel_size", 35))
        if ksize <= 0:
            raise ValueError(f"Morphological kernel_size must be > 0, got {ksize}.")
        # Ensure odd kernel size and fit within image dimensions
        ksize = min(ksize, max(3, min(h, w) | 1))
        if ksize % 2 == 0:
            ksize = max(3, ksize - 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        arr_u8 = np.clip(np.round(arr), 0, 255).astype(np.uint8)
        # Vessels are dark on a brighter retina, so closing removes dark vessels to estimate background
        background = cv2.morphologyEx(arr_u8, cv2.MORPH_CLOSE, kernel).astype(np.float32)
        bg_mean = float(np.mean(background))
        corrected = arr - background + bg_mean
        return _safe_to_uint8(corrected)

    raise ValueError(
        f"Unknown illumination correction method '{method}'. "
        "Supported: 'none', 'gaussian_subtract', 'gaussian_divide', 'morphological_closing'."
    )
