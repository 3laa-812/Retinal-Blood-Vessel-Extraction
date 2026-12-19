"""Unified vessel segmentation dispatcher."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.segmentation.thresholding import (
    threshold_adaptive,
    threshold_double,
    threshold_otsu,
)


def segment_vessels(
    response: np.ndarray,
    method: str = "otsu",
    config: dict[str, Any] | None = None,
    fov_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Segment a normalized vessel response map into a boolean mask."""
    config = config or {}
    if method == "otsu":
        return threshold_otsu(response, fov_mask=fov_mask, params=config)
    if method == "adaptive":
        return threshold_adaptive(response, fov_mask=fov_mask, params=config)
    if method == "double":
        low = float(config.get("low", 0.12))
        high = float(config.get("high", 0.30))
        connectivity = int(config.get("connectivity", 8))
        return threshold_double(
            response, low=low, high=high, fov_mask=fov_mask, connectivity=connectivity
        )
    raise ValueError(
        f"Unknown segmentation method '{method}'. Supported: 'otsu', 'adaptive', 'double'."
    )
