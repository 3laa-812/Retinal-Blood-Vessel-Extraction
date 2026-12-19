"""Single-entry pipeline orchestrator for retinal vessel extraction.

Strict separation: run_pipeline() NEVER accepts Ground Truth.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from src.data.drive_loader import validate_image_array
from src.enhancement.enhance import enhance_vessels
from src.pipeline.contracts import PipelineConfig, PipelineResult
from src.preprocessing.contrast import enhance_contrast
from src.preprocessing.denoising import denoise_image
from src.preprocessing.green_channel import extract_green_channel
from src.preprocessing.illumination import correct_illumination
from src.segmentation.postprocessing import postprocess_mask
from src.segmentation.segment import segment_vessels
from src.visualization.overlays import create_vessel_overlay


def run_pipeline(
    image: np.ndarray,
    config: PipelineConfig,
    fov_mask: np.ndarray | None = None,
) -> PipelineResult:
    """Execute the full classical vessel extraction pipeline.

    Stages:
        1. Validate & normalize input RGB image.
        2. Extract green channel.
        3. Illumination correction.
        4. Contrast enhancement (CLAHE / hist_eq / none).
        5. Optional denoising.
        6. Vessel enhancement (Frangi / Matched Filter / Morphology).
        7. Segmentation (Otsu / Adaptive / Double).
        8. FOV-aware morphological post-processing.
        9. Vessel overlay rendering.
    """
    t_total_start = time.perf_counter()
    stage_times_ms: dict[str, float] = {}

    t0 = time.perf_counter()
    input_rgb = validate_image_array(image)
    if fov_mask is not None:
        if fov_mask.shape != input_rgb.shape[:2]:
            raise ValueError(
                f"FOV mask shape {fov_mask.shape} does not match image shape {input_rgb.shape[:2]}."
            )
    active_fov = fov_mask if (config.apply_fov_mask and fov_mask is not None) else None
    stage_times_ms["validation"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    green = extract_green_channel(input_rgb)
    stage_times_ms["green_channel"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    illuminated = correct_illumination(
        green, method=config.illumination_method, params=config.illumination_params
    )
    stage_times_ms["illumination"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    contrasted = enhance_contrast(
        illuminated, method=config.contrast_method, params=config.contrast_params
    )
    stage_times_ms["contrast"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    preprocessed = denoise_image(
        contrasted, method=config.denoise_method, params=config.denoise_params
    )
    stage_times_ms["denoising"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    response = enhance_vessels(
        preprocessed, method=config.enhancement_method, config=config.enhancement_params
    )
    stage_times_ms["enhancement"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    raw_mask, seg_info = segment_vessels(
        response,
        method=config.segmentation_method,
        config=config.segmentation_params,
        fov_mask=active_fov,
    )
    stage_times_ms["segmentation"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    final_mask = postprocess_mask(
        raw_mask, fov_mask=active_fov, params=config.postprocess_params
    )
    stage_times_ms["postprocessing"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    overlay = create_vessel_overlay(input_rgb, final_mask)
    stage_times_ms["visualization"] = (time.perf_counter() - t0) * 1000.0

    stage_times_ms["total"] = (time.perf_counter() - t_total_start) * 1000.0

    metadata: dict[str, Any] = {
        "config": config.to_dict(),
        "config_cache_key": config.cache_key(),
        "fov_applied": active_fov is not None,
        "stage_times_ms": stage_times_ms,
        "segmentation_info": seg_info,
        "shapes": {
            "input_rgb": list(input_rgb.shape),
            "green": list(green.shape),
            "response": list(response.shape),
            "final_mask": list(final_mask.shape),
        },
        "dtypes": {
            "input_rgb": str(input_rgb.dtype),
            "green": str(green.dtype),
            "preprocessed": str(preprocessed.dtype),
            "response": str(response.dtype),
            "final_mask": str(final_mask.dtype),
        },
        "response_range": [float(np.min(response)), float(np.max(response))],
        "vessel_pixel_count": int(np.sum(final_mask)),
    }

    return PipelineResult(
        input_rgb=input_rgb,
        green=green,
        illuminated=illuminated,
        preprocessed=preprocessed,
        response=response,
        raw_mask=raw_mask,
        final_mask=final_mask,
        overlay=overlay,
        metadata=metadata,
    )
