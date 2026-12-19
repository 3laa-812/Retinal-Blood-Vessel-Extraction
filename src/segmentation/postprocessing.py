"""FOV-aware morphological post-processing for binary vessel masks."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from skimage.morphology import remove_small_objects


def _to_bool(mask: np.ndarray) -> np.ndarray:
    if mask.dtype == bool:
        return mask.copy()
    return (mask > 127) if float(np.max(mask)) > 1.0 else (mask > 0)


def postprocess_mask(
    mask: np.ndarray,
    fov_mask: np.ndarray | None = None,
    params: dict[str, Any] | None = None,
) -> np.ndarray:
    """Clean a binary vessel mask with optional morphology and FOV enforcement.

    Does not mutate input arrays in-place.
    Params:
        - opening_radius: int >= 0 (disk/ellipse radius for morphological opening)
        - closing_radius: int >= 0 (disk/ellipse radius for morphological closing)
        - min_size: int >= 0 (minimum connected component area in pixels)
        - connectivity: 1 (4-conn) or 2 (8-conn) for component filtering (default 2)
    """
    if mask is None or not isinstance(mask, np.ndarray):
        raise ValueError("mask must be a numpy ndarray.")
    if mask.size == 0 or mask.ndim != 2:
        raise ValueError(f"Expected non-empty 2D mask, got shape {getattr(mask, 'shape', None)}.")

    params = params or {}
    clean = _to_bool(mask)

    fov_bool: np.ndarray | None = None
    if fov_mask is not None:
        if fov_mask.shape != clean.shape:
            raise ValueError(
                f"FOV mask shape {fov_mask.shape} does not match mask shape {clean.shape}."
            )
        fov_bool = _to_bool(fov_mask)
        clean &= fov_bool

    opening_radius = int(params.get("opening_radius", 0))
    closing_radius = int(params.get("closing_radius", 0))
    min_size = int(params.get("min_size", 0))
    connectivity = int(params.get("connectivity", 2))

    if opening_radius < 0 or closing_radius < 0 or min_size < 0:
        raise ValueError("opening_radius, closing_radius, and min_size must be >= 0.")

    if opening_radius > 0:
        k = 2 * opening_radius + 1
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        clean = cv2.morphologyEx(clean.astype(np.uint8), cv2.MORPH_OPEN, se) > 0

    if closing_radius > 0:
        k = 2 * closing_radius + 1
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        clean = cv2.morphologyEx(clean.astype(np.uint8), cv2.MORPH_CLOSE, se) > 0

    if min_size > 0 and np.any(clean):
        try:
            clean = remove_small_objects(clean, max_size=min_size - 1, connectivity=connectivity)
        except TypeError:
            clean = remove_small_objects(clean, min_size=min_size, connectivity=connectivity)

    if fov_bool is not None:
        clean &= fov_bool

    return np.ascontiguousarray(clean, dtype=bool)
