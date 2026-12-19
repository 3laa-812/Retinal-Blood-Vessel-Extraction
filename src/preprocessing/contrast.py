"""Contrast enhancement (CLAHE and Histogram Equalization baseline)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def enhance_contrast(
    gray: np.ndarray,
    method: str = "clahe",
    params: dict[str, Any] | None = None,
) -> np.ndarray:
    """Enhance local or global contrast of a 2D grayscale image.

    Methods:
        - 'none': Return uint8 copy unchanged.
        - 'clahe': Contrast Limited Adaptive Histogram Equalization.
        - 'hist_eq': Global Histogram Equalization (baseline).
    """
    if gray is None or not isinstance(gray, np.ndarray):
        raise ValueError("Input gray image must be a numpy ndarray.")
    if gray.size == 0 or gray.ndim != 2:
        raise ValueError(f"Expected non-empty 2D grayscale image, got shape {getattr(gray, 'shape', None)}.")

    params = params or {}
    if np.issubdtype(gray.dtype, np.floating):
        if np.any(~np.isfinite(gray)):
            raise ValueError("Input image contains NaN or Inf.")
        max_v = float(np.max(gray))
        arr_u8 = np.clip(gray * 255.0 if max_v <= 1.0 else gray, 0, 255).astype(np.uint8)
    else:
        arr_u8 = np.clip(gray, 0, 255).astype(np.uint8)

    if method == "none":
        return arr_u8.copy()

    if method == "clahe":
        clip_limit = float(params.get("clip_limit", 2.0))
        if clip_limit <= 0:
            raise ValueError(f"CLAHE clip_limit must be > 0, got {clip_limit}.")
        tile_raw = params.get("tile_grid_size", [8, 8])
        if not isinstance(tile_raw, (list, tuple)) or len(tile_raw) != 2:
            raise ValueError(f"tile_grid_size must be a 2-element sequence, got {tile_raw}.")
        th, tw = int(tile_raw[0]), int(tile_raw[1])
        if th <= 0 or tw <= 0:
            raise ValueError(f"tile_grid_size values must be > 0, got {(th, tw)}.")
        h, w = arr_u8.shape
        th = min(th, max(1, h // 2))
        tw = min(tw, max(1, w // 2))
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tw, th))
        return np.ascontiguousarray(clahe.apply(arr_u8))

    if method == "hist_eq":
        return np.ascontiguousarray(cv2.equalizeHist(arr_u8))

    raise ValueError(
        f"Unknown contrast enhancement method '{method}'. Supported: 'none', 'clahe', 'hist_eq'."
    )
