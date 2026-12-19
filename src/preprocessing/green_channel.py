"""Green channel extraction from RGB retinal fundus images."""

from __future__ import annotations

import numpy as np


def extract_green_channel(image_rgb: np.ndarray) -> np.ndarray:
    """Extract the green channel (index 1) from an RGB image.

    Args:
        image_rgb: Input RGB image of shape (H, W, 3).

    Returns:
        2D numpy array of shape (H, W) with the same dtype as input (copy, not a view).

    Raises:
        ValueError: If input is not a 3-channel (H, W, 3) array or is empty.
    """
    if image_rgb is None or not isinstance(image_rgb, np.ndarray):
        raise ValueError("image_rgb must be a numpy ndarray.")
    if image_rgb.size == 0:
        raise ValueError("image_rgb cannot be empty.")
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(
            f"Expected RGB image with shape (H, W, 3), got {image_rgb.shape}."
        )
    return np.ascontiguousarray(image_rgb[:, :, 1].copy())
