"""Optional denoising filters (Median, Gaussian, Bilateral)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def denoise_image(
    image: np.ndarray,
    method: str = "none",
    params: dict[str, Any] | None = None,
) -> np.ndarray:
    """Apply optional denoising to a 2D grayscale image.

    Methods:
        - 'none': Return a copy unchanged.
        - 'median': Median filter (odd ksize >= 3).
        - 'gaussian': Gaussian blur (sigma > 0).
        - 'bilateral': Edge-preserving bilateral filter.
    """
    if image is None or not isinstance(image, np.ndarray):
        raise ValueError("Input image must be a numpy ndarray.")
    if image.size == 0 or image.ndim != 2:
        raise ValueError(f"Expected non-empty 2D image, got shape {getattr(image, 'shape', None)}.")

    params = params or {}
    arr_u8 = np.clip(image, 0, 255).astype(np.uint8, copy=True)
    h, w = arr_u8.shape

    if method == "none":
        return arr_u8

    if method == "median":
        ksize = int(params.get("ksize", 3))
        if ksize < 3 or ksize % 2 == 0:
            raise ValueError(f"Median filter ksize must be an odd integer >= 3, got {ksize}.")
        ksize = min(ksize, max(3, (min(h, w) - 1) | 1))
        if ksize % 2 == 0:
            ksize = max(3, ksize - 1)
        if min(h, w) < 3:
            return arr_u8
        return np.ascontiguousarray(cv2.medianBlur(arr_u8, ksize))

    if method == "gaussian":
        sigma = float(params.get("sigma", 0.8))
        if sigma <= 0:
            raise ValueError(f"Gaussian denoise sigma must be > 0, got {sigma}.")
        blurred = cv2.GaussianBlur(arr_u8, ksize=(0, 0), sigmaX=sigma, sigmaY=sigma)
        return np.ascontiguousarray(blurred)

    if method == "bilateral":
        d = int(params.get("d", 5))
        sigma_color = float(params.get("sigma_color", 25.0))
        sigma_space = float(params.get("sigma_space", 25.0))
        if d <= 0 or sigma_color <= 0 or sigma_space <= 0:
            raise ValueError("Bilateral filter parameters d, sigma_color, sigma_space must be > 0.")
        return np.ascontiguousarray(cv2.bilateralFilter(arr_u8, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space))

    raise ValueError(
        f"Unknown denoising method '{method}'. Supported: 'none', 'median', 'gaussian', 'bilateral'."
    )
