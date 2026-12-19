"""Unit tests for preprocessing and vessel enhancement modules (Member 1)."""

import numpy as np
import pytest

from src.enhancement.frangi import frangi_response
from src.enhancement.matched_filter import matched_filter_response
from src.enhancement.morphology import morphology_response
from src.preprocessing.contrast import enhance_contrast
from src.preprocessing.denoising import denoise_image
from src.preprocessing.green_channel import extract_green_channel
from src.preprocessing.illumination import correct_illumination


def test_green_channel_selection_and_copy():
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    img[:, :, 0] = 10
    img[:, :, 1] = 120
    img[:, :, 2] = 240
    green = extract_green_channel(img)
    assert green.shape == (32, 32)
    assert green.dtype == np.uint8
    assert np.all(green == 120)
    # Ensure no in-place aliasing
    green[0, 0] = 0
    assert img[0, 0, 1] == 120


def test_illumination_and_contrast_preserve_shape_and_finite():
    rng = np.random.default_rng(7)
    gray = rng.integers(30, 200, size=(64, 64), dtype=np.uint8)
    for method in ["none", "gaussian_subtract", "gaussian_divide", "morphological_closing"]:
        corr = correct_illumination(gray, method=method)
        assert corr.shape == gray.shape
        assert corr.dtype == np.uint8
        assert np.all(np.isfinite(corr))

    for cm in ["none", "clahe", "hist_eq"]:
        enh = enhance_contrast(gray, method=cm)
        assert enh.shape == gray.shape
        assert enh.dtype == np.uint8


def test_constant_image_produces_zero_finite_response():
    const_img = np.full((48, 48), 128, dtype=np.uint8)
    for fn in [frangi_response, matched_filter_response, morphology_response]:
        resp = fn(const_img)
        assert resp.shape == (48, 48)
        assert resp.dtype == np.float32
        assert np.all(np.isfinite(resp))
        assert np.all(resp == 0.0)


def test_small_image_does_not_fail():
    small = np.random.default_rng(1).integers(0, 255, size=(16, 16), dtype=np.uint8)
    corr = correct_illumination(small, method="morphological_closing", params={"kernel_size": 35})
    enh = enhance_contrast(corr, method="clahe", params={"clip_limit": 2.0, "tile_grid_size": [8, 8]})
    den = denoise_image(enh, method="median", params={"ksize": 3})
    resp = frangi_response(den, sigmas=[1.0, 2.0])
    assert resp.shape == (16, 16)
    assert np.all(np.isfinite(resp))


def test_invalid_parameters_raise_value_error():
    img = np.zeros((32, 32), dtype=np.uint8)
    with pytest.raises(ValueError):
        correct_illumination(img, method="invalid_method")
    with pytest.raises(ValueError):
        correct_illumination(img, method="gaussian_subtract", params={"sigma": -5})
    with pytest.raises(ValueError):
        enhance_contrast(img, method="clahe", params={"clip_limit": 0})
    with pytest.raises(ValueError):
        denoise_image(img, method="median", params={"ksize": 4})
    with pytest.raises(ValueError):
        frangi_response(img, sigmas=[-1.0])
    with pytest.raises(ValueError):
        matched_filter_response(img, widths=[0.0])


def test_polarity_dark_vessel_vs_bright_vessel():
    img_dark_vessel = np.full((64, 64), 200, dtype=np.uint8)
    img_dark_vessel[30:34, 10:54] = 40  # dark horizontal vessel

    img_bright_vessel = np.full((64, 64), 40, dtype=np.uint8)
    img_bright_vessel[30:34, 10:54] = 200  # bright horizontal vessel

    for fn in [
        lambda im, br: frangi_response(im, sigmas=[1.5], params={"black_ridges": br}),
        lambda im, br: matched_filter_response(im, widths=[1.5], params={"black_ridges": br}),
        lambda im, br: morphology_response(im, params={"kernel_sizes": [7], "black_ridges": br}),
    ]:
        r_dark = fn(img_dark_vessel, True)
        r_bright = fn(img_bright_vessel, False)
        assert float(np.mean(r_dark[30:34, 15:49])) > float(np.mean(r_dark[5:15, 15:49]))
        assert float(np.mean(r_bright[30:34, 15:49])) > float(np.mean(r_bright[5:15, 15:49]))
