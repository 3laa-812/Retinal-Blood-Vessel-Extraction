"""Integration tests for pipeline orchestrator, contracts, and exports (Member 3)."""

import io
import json

import numpy as np
import pytest
from PIL import Image

from src.data.drive_loader import generate_synthetic_retinal_sample, validate_image_array
from src.export.exporter import (
    image_to_png_bytes,
    mask_to_png_bytes,
    metrics_to_csv_bytes,
)
from src.pipeline.contracts import PipelineConfig
from src.pipeline.orchestrator import run_pipeline


def test_pipeline_shapes_and_inference_without_gt():
    sample = generate_synthetic_retinal_sample("test_01", size=(128, 128), seed=42)
    cfg = PipelineConfig()
    res = run_pipeline(sample.image_rgb, cfg, fov_mask=sample.fov_mask)

    assert res.input_rgb.shape == (128, 128, 3)
    assert res.green.shape == (128, 128)
    assert res.preprocessed.shape == (128, 128)
    assert res.response.shape == (128, 128)
    assert res.response.dtype == np.float32
    assert res.final_mask.shape == (128, 128)
    assert res.final_mask.dtype == bool
    assert res.overlay.shape == (128, 128, 3)
    assert "total" in res.metadata["stage_times_ms"]


def test_config_serialization_and_cache_key_changes():
    c1 = PipelineConfig()
    c2 = PipelineConfig(enhancement_method="matched_filter")
    assert c1.cache_key() != c2.cache_key()
    c1_roundtrip = PipelineConfig.from_json(c1.to_json())
    assert c1_roundtrip.cache_key() == c1.cache_key()


def test_grayscale_and_rgba_and_invalid_images():
    gray = np.full((32, 32), 100, dtype=np.uint8)
    rgba = np.full((32, 32, 4), 100, dtype=np.uint8)
    cfg = PipelineConfig()

    res_g = run_pipeline(gray, cfg)
    res_a = run_pipeline(rgba, cfg)
    assert res_g.final_mask.shape == (32, 32)
    assert res_a.final_mask.shape == (32, 32)

    with pytest.raises(ValueError):
        validate_image_array(np.zeros((4, 4, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        validate_image_array(np.zeros((32, 32, 5), dtype=np.uint8))


def test_exports_are_valid_and_openable():
    sample = generate_synthetic_retinal_sample("exp_01", size=(64, 64), seed=5)
    cfg = PipelineConfig()
    res = run_pipeline(sample.image_rgb, cfg, fov_mask=sample.fov_mask)

    mask_bytes = mask_to_png_bytes(res.final_mask)
    overlay_bytes = image_to_png_bytes(res.overlay)
    csv_bytes = metrics_to_csv_bytes([{"sample_id": "exp_01", "f1": 0.75}])
    cfg_parsed = json.loads(cfg.to_json())

    with Image.open(io.BytesIO(mask_bytes)) as m_img:
        assert m_img.size == (64, 64)
        assert m_img.mode == "L"
    with Image.open(io.BytesIO(overlay_bytes)) as o_img:
        assert o_img.size == (64, 64)
        assert o_img.mode == "RGB"
    assert b"sample_id,f1" in csv_bytes
    assert cfg_parsed["enhancement_method"] == "frangi"

    from src.visualization.overlays import create_error_overlay, create_response_heatmap

    heat = create_response_heatmap(res.response)
    err = create_error_overlay(sample.image_rgb, res.final_mask, sample.ground_truth, sample.fov_mask)
    assert heat.shape == (64, 64, 3) and heat.dtype == np.uint8
    assert err.shape == (64, 64, 3) and err.dtype == np.uint8
