"""Multi-orientation 2D Gaussian Matched Filter for retinal vessel enhancement."""

from __future__ import annotations

from typing import Any, Sequence

import cv2
import numpy as np


def _create_matched_filter_kernel(
    sigma: float,
    length: int,
    angle_deg: float,
    black_ridges: bool = True,
) -> np.ndarray:
    """Build a zero-mean 2D Gaussian-profile linear kernel rotated by angle_deg."""
    ksize = max(7, int(np.ceil(max(length, 6.0 * sigma))) | 1)
    if ksize % 2 == 0:
        ksize += 1
    half = ksize // 2

    yy, xx = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float32)
    theta = np.deg2rad(angle_deg)
    u = xx * np.cos(theta) + yy * np.sin(theta)   # along vessel direction
    v = -xx * np.sin(theta) + yy * np.cos(theta)  # perpendicular to vessel

    half_len = length / 2.0
    mask = (np.abs(u) <= half_len) & (np.abs(v) <= 3.0 * sigma)
    profile = np.exp(-(v**2) / (2.0 * (sigma**2)))

    # Dark vessels have negative intensity relative to background
    if black_ridges:
        kernel = -profile
    else:
        kernel = profile

    kernel = np.where(mask, kernel, 0.0).astype(np.float32)
    n_active = int(np.sum(mask))
    if n_active > 0:
        mean_val = float(np.sum(kernel)) / float(n_active)
        kernel = np.where(mask, kernel - mean_val, 0.0).astype(np.float32)

    norm = float(np.sum(np.abs(kernel)))
    if norm > 1e-8:
        kernel /= norm
    return kernel


def matched_filter_response(
    image: np.ndarray,
    angles: Sequence[float] | None = None,
    widths: Sequence[float] | None = None,
    params: dict[str, Any] | None = None,
) -> np.ndarray:
    """Compute normalized multi-orientation Matched Filter vessel response in [0, 1].

    Args:
        image: 2D preprocessed grayscale image.
        angles: Orientations in degrees (default: 12 orientations from 0 to 165).
        widths: Gaussian sigma widths (default: [1.5, 2.0]).
        params: Optional dict with 'length', 'black_ridges', 'num_orientations'.
    """
    if image is None or not isinstance(image, np.ndarray):
        raise ValueError("Input image must be a numpy ndarray.")
    if image.size == 0 or image.ndim != 2:
        raise ValueError(f"Expected non-empty 2D image, got shape {getattr(image, 'shape', None)}.")

    params = params or {}
    if angles is None:
        num_orientations = int(params.get("num_orientations", 12))
        if num_orientations <= 0:
            raise ValueError(f"num_orientations must be > 0, got {num_orientations}.")
        angles = np.linspace(0.0, 180.0, num_orientations, endpoint=False).tolist()

    if widths is None:
        widths = params.get("widths", [1.5, 2.0])
    widths_list = [float(w) for w in widths]
    if not widths_list or any(w <= 0 for w in widths_list):
        raise ValueError(f"Matched filter widths must be positive, got {widths_list}.")

    length = int(params.get("length", 9))
    if length <= 0:
        raise ValueError(f"Matched filter length must be > 0, got {length}.")
    black_ridges = bool(params.get("black_ridges", True))

    arr = image.astype(np.float32, copy=True)
    if np.any(~np.isfinite(arr)):
        raise ValueError("Input image contains NaN or Inf.")
    if float(np.max(arr) - np.min(arr)) <= 1e-12:
        return np.zeros(arr.shape, dtype=np.float32)

    if float(np.max(arr)) > 1.0:
        arr = arr / 255.0

    max_resp = np.zeros(arr.shape, dtype=np.float32)
    for sigma in widths_list:
        for angle in angles:
            kernel = _create_matched_filter_kernel(
                sigma=sigma, length=length, angle_deg=float(angle), black_ridges=black_ridges
            )
            conv = cv2.filter2D(arr, ddepth=cv2.CV_32F, kernel=kernel, borderType=cv2.BORDER_REFLECT_101)
            max_resp = np.maximum(max_resp, conv)

    max_resp = np.nan_to_num(max_resp, nan=0.0, posinf=0.0, neginf=0.0)
    max_resp = np.maximum(max_resp, 0.0)
    m_max = float(np.max(max_resp))
    if m_max <= 1e-12:
        return np.zeros(arr.shape, dtype=np.float32)
    return np.ascontiguousarray(np.clip(max_resp / m_max, 0.0, 1.0), dtype=np.float32)
