"""Optional structural skeleton analysis (length, endpoints, branch points).

Neighborhood definition:
    Uses 8-connected Moore neighborhood on the 1-pixel-wide binary skeleton:
    - Endpoint: skeleton pixel with exactly 1 skeleton neighbor.
    - Branch point: skeleton pixel with >= 3 skeleton neighbors.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import convolve
from skimage.morphology import skeletonize


def analyze_skeleton(
    mask: np.ndarray,
    fov_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute structural skeleton statistics for a binary vessel mask."""
    if mask is None or not isinstance(mask, np.ndarray) or mask.ndim != 2:
        raise ValueError("mask must be a 2D numpy array.")

    binary = mask.astype(bool, copy=True)
    if fov_mask is not None:
        if fov_mask.shape != binary.shape:
            raise ValueError("fov_mask shape must match mask shape.")
        binary &= fov_mask.astype(bool)

    if not np.any(binary):
        return {
            "skeleton_length": 0,
            "endpoints": 0,
            "branch_points": 0,
            "neighborhood": "8-connected",
        }

    skel = skeletonize(binary).astype(np.uint8)
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    neighbor_count = convolve(skel, kernel, mode="constant", cval=0)

    skel_bool = skel > 0
    endpoints = int(np.sum(skel_bool & (neighbor_count == 1)))
    branch_points = int(np.sum(skel_bool & (neighbor_count >= 3)))

    return {
        "skeleton_length": int(np.sum(skel_bool)),
        "endpoints": endpoints,
        "branch_points": branch_points,
        "neighborhood": "8-connected",
    }
