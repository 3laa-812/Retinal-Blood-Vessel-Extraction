"""Unified vessel enhancement dispatcher."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.enhancement.frangi import frangi_response
from src.enhancement.matched_filter import matched_filter_response
from src.enhancement.morphology import morphology_response


def enhance_vessels(
    image: np.ndarray,
    method: str = "frangi",
    config: dict[str, Any] | None = None,
) -> np.ndarray:
    """Compute a normalized [0, 1] float32 vessel response map."""
    config = config or {}
    if method == "frangi":
        return frangi_response(image, sigmas=config.get("sigmas"), params=config)
    if method == "matched_filter":
        return matched_filter_response(
            image, angles=config.get("angles"), widths=config.get("widths"), params=config
        )
    if method == "morphology":
        return morphology_response(image, params=config)
    raise ValueError(
        f"Unknown vessel enhancement method '{method}'. "
        "Supported: 'frangi', 'matched_filter', 'morphology'."
    )
