"""Thresholding strategies for vessel response maps: Otsu, Adaptive, Double (Hysteresis)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter, label, uniform_filter
from skimage.filters import threshold_otsu as skimage_otsu


def _validate_response_and_fov(
    response: np.ndarray,
    fov_mask: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    if response is None or not isinstance(response, np.ndarray):
        raise ValueError("response must be a numpy ndarray.")
    if response.size == 0 or response.ndim != 2:
        raise ValueError(f"Expected non-empty 2D response, got shape {getattr(response, 'shape', None)}.")
    resp = response.astype(np.float32, copy=True)
    if np.any(~np.isfinite(resp)):
        raise ValueError("response contains NaN or Inf.")

    fov_bool: np.ndarray | None = None
    if fov_mask is not None:
        if fov_mask.shape != resp.shape:
            raise ValueError(
                f"FOV mask shape {fov_mask.shape} does not match response shape {resp.shape}."
            )
        fov_bool = _to_bool_mask(fov_mask)
    return resp, fov_bool


def _to_bool_mask(mask: np.ndarray) -> np.ndarray:
    if mask.dtype == bool:
        return mask.copy()
    max_v = float(np.max(mask))
    if max_v > 1.0:
        return mask > 127
    return mask > 0


def threshold_otsu(
    response: np.ndarray,
    fov_mask: np.ndarray | None = None,
    params: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply Otsu thresholding on normalized response, restricted to FOV if provided.

    Returns:
        (binary_mask, info_dict) where info_dict records 'threshold',
        'threshold_full_image', and histogram summaries for FOV vs full image.
    """
    _ = params or {}
    resp, fov_bool = _validate_response_and_fov(response, fov_mask)

    full_vals = resp.ravel()
    if float(np.max(full_vals) - np.min(full_vals)) <= 1e-12:
        thresh_full = float(np.max(full_vals))
    else:
        thresh_full = float(skimage_otsu(full_vals))

    if fov_bool is not None:
        fov_vals = resp[fov_bool]
        if fov_vals.size == 0 or float(np.max(fov_vals) - np.min(fov_vals)) <= 1e-12:
            return np.zeros(resp.shape, dtype=bool), {
                "method": "otsu",
                "threshold": thresh_full,
                "threshold_full_image": thresh_full,
                "constant_response": True,
            }
        thresh = float(skimage_otsu(fov_vals))
        mask = (resp >= thresh) & fov_bool
        fov_hist, bin_edges = np.histogram(fov_vals, bins=32, range=(0.0, 1.0))
        full_hist, _ = np.histogram(full_vals, bins=32, range=(0.0, 1.0))
        info = {
            "method": "otsu",
            "threshold": thresh,
            "threshold_full_image": thresh_full,
            "fov_hist": fov_hist.tolist(),
            "full_hist": full_hist.tolist(),
            "bin_edges": bin_edges.tolist(),
        }
    else:
        if float(np.max(full_vals) - np.min(full_vals)) <= 1e-12:
            return np.zeros(resp.shape, dtype=bool), {
                "method": "otsu",
                "threshold": thresh_full,
                "threshold_full_image": thresh_full,
                "constant_response": True,
            }
        thresh = thresh_full
        mask = resp >= thresh
        full_hist, bin_edges = np.histogram(full_vals, bins=32, range=(0.0, 1.0))
        info = {
            "method": "otsu",
            "threshold": thresh,
            "threshold_full_image": thresh_full,
            "full_hist": full_hist.tolist(),
            "bin_edges": bin_edges.tolist(),
        }

    return np.ascontiguousarray(mask, dtype=bool), info


def threshold_adaptive(
    response: np.ndarray,
    fov_mask: np.ndarray | None = None,
    params: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply local adaptive thresholding (mean or gaussian) on vessel response.

    Params:
        - mode: 'gaussian' (default) or 'mean'
        - block_size: odd integer >= 3 (default 15)
        - c: offset subtracted from local mean (default -0.05; negative c requires response > local_mean + |c|)
    """
    params = params or {}
    resp, fov_bool = _validate_response_and_fov(response, fov_mask)

    mode = str(params.get("mode", "gaussian")).lower()
    if mode not in ("gaussian", "mean"):
        raise ValueError(f"Adaptive threshold mode must be 'gaussian' or 'mean', got '{mode}'.")

    block_size = int(params.get("block_size", 15))
    if block_size < 3 or block_size % 2 == 0:
        raise ValueError(f"Adaptive threshold block_size must be an odd integer >= 3, got {block_size}.")

    c_val = float(params.get("c", -0.05))

    if mode == "mean":
        local_ref = uniform_filter(resp, size=block_size, mode="reflect")
    else:
        sigma = max(1.0, (block_size - 1) / 6.0)
        local_ref = gaussian_filter(resp, sigma=sigma, mode="reflect")

    mask = resp > (local_ref - c_val)
    if fov_bool is not None:
        mask &= fov_bool

    return np.ascontiguousarray(mask, dtype=bool), {
        "method": "adaptive",
        "mode": mode,
        "block_size": block_size,
        "c": c_val,
    }


def threshold_double(
    response: np.ndarray,
    low: float,
    high: float,
    fov_mask: np.ndarray | None = None,
    connectivity: int = 8,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply double (hysteresis) thresholding with 4- or 8-connectivity.

    Strong pixels (response >= high) seed connected components; weak pixels
    (response >= low) are retained only if connected to at least one strong pixel.
    """
    resp, fov_bool = _validate_response_and_fov(response, fov_mask)

    low_f = float(low)
    high_f = float(high)
    if low_f < 0.0 or high_f > 1.0 or low_f > high_f:
        raise ValueError(
            f"Double threshold requires 0 <= low <= high <= 1, got low={low_f}, high={high_f}."
        )
    if connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity}.")

    strong = resp >= high_f
    weak = resp >= low_f
    if fov_bool is not None:
        strong &= fov_bool
        weak &= fov_bool

    if connectivity == 4:
        structure = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=int)
    else:
        structure = np.ones((3, 3), dtype=int)

    labeled, num_features = label(weak, structure=structure)
    if num_features == 0:
        mask = np.zeros(resp.shape, dtype=bool)
    else:
        strong_labels = np.unique(labeled[strong])
        strong_labels = strong_labels[strong_labels > 0]
        mask = np.isin(labeled, strong_labels)

    if fov_bool is not None:
        mask &= fov_bool

    return np.ascontiguousarray(mask, dtype=bool), {
        "method": "double",
        "low": low_f,
        "high": high_f,
        "connectivity": connectivity,
        "strong_pixels": int(np.sum(strong)),
        "weak_pixels": int(np.sum(weak)),
    }
