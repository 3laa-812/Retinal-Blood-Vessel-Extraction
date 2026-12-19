"""Overlay and heatmap visualizations for retinal vessel segmentation."""

from __future__ import annotations

import matplotlib
import numpy as np


def create_vessel_overlay(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int] = (0, 255, 128),
    alpha: float = 0.55,
) -> np.ndarray:
    """Blend a binary vessel mask onto an RGB image without mutating inputs."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Expected RGB (H, W, 3) image, got {image_rgb.shape}.")
    if mask.shape != image_rgb.shape[:2]:
        raise ValueError(f"Mask shape {mask.shape} does not match image {image_rgb.shape[:2]}.")

    out = image_rgb.astype(np.float32, copy=True)
    m = mask.astype(bool)
    col = np.array(color, dtype=np.float32)
    out[m] = (1.0 - alpha) * out[m] + alpha * col
    return np.clip(out, 0, 255).astype(np.uint8)


def create_error_overlay(
    image_rgb: np.ndarray,
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    fov_mask: np.ndarray | None = None,
    alpha: float = 0.65,
) -> np.ndarray:
    """Create TP/FP/FN error overlay inside FOV.

    Colors:
        - TP (both vessel): Green (0, 230, 80)
        - FP (predicted only): Red (255, 50, 50)
        - FN (GT only): Cyan/Blue (40, 160, 255)
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Expected RGB (H, W, 3) image, got {image_rgb.shape}.")
    hw = image_rgb.shape[:2]
    if prediction.shape != hw or ground_truth.shape != hw:
        raise ValueError("prediction and ground_truth shapes must match image_rgb.")

    pred = prediction.astype(bool)
    gt = ground_truth.astype(bool)
    if fov_mask is not None:
        if fov_mask.shape != hw:
            raise ValueError("fov_mask shape must match image_rgb.")
        fov = fov_mask.astype(bool)
    else:
        fov = np.ones(hw, dtype=bool)

    tp = pred & gt & fov
    fp = pred & (~gt) & fov
    fn = (~pred) & gt & fov

    out = image_rgb.astype(np.float32, copy=True)
    out[tp] = (1.0 - alpha) * out[tp] + alpha * np.array([0.0, 230.0, 80.0], dtype=np.float32)
    out[fp] = (1.0 - alpha) * out[fp] + alpha * np.array([255.0, 50.0, 50.0], dtype=np.float32)
    out[fn] = (1.0 - alpha) * out[fn] + alpha * np.array([40.0, 160.0, 255.0], dtype=np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def create_response_heatmap(
    response: np.ndarray,
    cmap_name: str = "inferno",
) -> np.ndarray:
    """Convert a [0, 1] float response map into an RGB uint8 heatmap."""
    if response.ndim != 2:
        raise ValueError(f"Expected 2D response map, got {response.shape}.")
    clipped = np.clip(response.astype(np.float32), 0.0, 1.0)
    cmap = matplotlib.colormaps[cmap_name]
    rgba = cmap(clipped)
    rgb = (rgba[:, :, :3] * 255.0).astype(np.uint8)
    return np.ascontiguousarray(rgb)
