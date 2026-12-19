"""Multiscale Hessian-based Frangi vesselness filter."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from skimage.filters import frangi


def _normalize_response(resp: np.ndarray) -> np.ndarray:
    resp = np.nan_to_num(resp.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    resp = np.maximum(resp, 0.0)
    max_val = float(np.max(resp))
    if max_val <= 1e-12:
        return np.zeros(resp.shape, dtype=np.float32)
    min_val = float(np.min(resp))
    if max_val - min_val <= 1e-12:
        return np.zeros(resp.shape, dtype=np.float32)
    norm = (resp - min_val) / (max_val - min_val)
    return np.ascontiguousarray(np.clip(norm, 0.0, 1.0), dtype=np.float32)


def frangi_response(
    image: np.ndarray,
    sigmas: Sequence[float] | None = None,
    params: dict[str, Any] | None = None,
) -> np.ndarray:
    """Compute normalized multiscale Frangi vesselness response in [0, 1].

    Args:
        image: 2D preprocessed grayscale image.
        sigmas: Sequence of Gaussian scales (e.g., [1.0, 2.0, 3.0]).
        params: Optional dict with 'alpha', 'beta', 'gamma', 'black_ridges'.

    Returns:
        float32 array of shape (H, W) with values in [0.0, 1.0].
    """
    if image is None or not isinstance(image, np.ndarray):
        raise ValueError("Input image must be a numpy ndarray.")
    if image.size == 0 or image.ndim != 2:
        raise ValueError(f"Expected non-empty 2D image, got shape {getattr(image, 'shape', None)}.")

    params = params or {}
    if sigmas is None:
        sigmas = params.get("sigmas", [1.0, 2.0, 3.0])
    sigmas_list = [float(s) for s in sigmas]
    if not sigmas_list or any(s <= 0 for s in sigmas_list):
        raise ValueError(f"Frangi sigmas must be non-empty positive numbers, got {sigmas_list}.")

    alpha = float(params.get("alpha", 0.5))
    beta = float(params.get("beta", 0.5))
    gamma = params.get("gamma", None)
    if gamma is not None:
        gamma = float(gamma)
        if gamma <= 0:
            raise ValueError(f"Frangi gamma must be > 0, got {gamma}.")
    if alpha <= 0 or beta <= 0:
        raise ValueError(f"Frangi alpha and beta must be > 0, got alpha={alpha}, beta={beta}.")

    black_ridges = bool(params.get("black_ridges", True))

    arr = image.astype(np.float32, copy=True)
    if np.any(~np.isfinite(arr)):
        raise ValueError("Input image contains NaN or Inf.")
    if float(np.max(arr) - np.min(arr)) <= 1e-12:
        return np.zeros(arr.shape, dtype=np.float32)

    if float(np.max(arr)) > 1.0:
        arr = arr / 255.0

    resp = frangi(
        arr,
        sigmas=sigmas_list,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        black_ridges=black_ridges,
        mode="reflect",
    )
    return _normalize_response(resp)
