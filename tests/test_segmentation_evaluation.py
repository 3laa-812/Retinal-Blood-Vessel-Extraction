"""Unit tests for segmentation, post-processing, and FOV-aware evaluation (Member 2)."""

import numpy as np
import pytest

from src.evaluation.dataset_eval import evaluate_dataset
from src.evaluation.metrics import calculate_metrics
from src.evaluation.skeleton import analyze_skeleton
from src.segmentation.postprocessing import postprocess_mask
from src.segmentation.thresholding import (
    threshold_adaptive,
    threshold_double,
    threshold_otsu,
)


def test_perfect_prediction_gives_ones():
    gt = np.zeros((32, 32), dtype=bool)
    gt[10:20, 14:18] = True
    fov = np.ones((32, 32), dtype=bool)
    resp = gt.astype(np.float32)

    m = calculate_metrics(gt, gt, fov_mask=fov, response=resp)
    assert m["sensitivity"] == 1.0
    assert m["specificity"] == 1.0
    assert m["precision"] == 1.0
    assert m["f1"] == 1.0
    assert m["accuracy"] == 1.0
    assert m["roc_auc"] == 1.0


def test_empty_prediction_reflects_fn_and_no_nan():
    gt = np.zeros((32, 32), dtype=bool)
    gt[10:20, 14:18] = True
    pred = np.zeros((32, 32), dtype=bool)
    fov = np.ones((32, 32), dtype=bool)

    m = calculate_metrics(pred, gt, fov_mask=fov, zero_division=0.0)
    assert m["tp"] == 0
    assert m["fn"] == 40
    assert m["sensitivity"] == 0.0
    assert m["precision"] == 0.0
    assert not np.isnan(m["f1"])


def test_outside_fov_pixels_do_not_affect_metrics():
    fov = np.zeros((32, 32), dtype=bool)
    fov[4:28, 4:28] = True

    gt = np.zeros((32, 32), dtype=bool)
    gt[10:20, 14:18] = True

    pred_clean = gt.copy()
    pred_dirty_outside = gt.copy()
    pred_dirty_outside[0:3, 0:3] = True  # outside FOV

    m1 = calculate_metrics(pred_clean, gt, fov_mask=fov)
    m2 = calculate_metrics(pred_dirty_outside, gt, fov_mask=fov)
    assert m1 == m2


def test_shape_mismatch_raises_value_error():
    a = np.zeros((32, 32), dtype=bool)
    b = np.zeros((32, 30), dtype=bool)
    with pytest.raises(ValueError):
        calculate_metrics(a, b)
    with pytest.raises(ValueError):
        calculate_metrics(a, a, fov_mask=b)


def test_mask_dtypes_interpreted_correctly():
    gt_bool = np.zeros((16, 16), dtype=bool)
    gt_bool[4:8, 4:8] = True
    pred_u8_255 = gt_bool.astype(np.uint8) * 255
    pred_f32 = gt_bool.astype(np.float32)

    m1 = calculate_metrics(pred_u8_255, gt_bool)
    m2 = calculate_metrics(pred_f32, gt_bool)
    assert m1["f1"] == 1.0
    assert m2["f1"] == 1.0


def test_thresholding_respects_fov_and_no_inplace_mutation():
    resp = np.random.default_rng(42).uniform(0.0, 1.0, size=(32, 32)).astype(np.float32)
    resp_orig = resp.copy()
    fov = np.zeros((32, 32), dtype=bool)
    fov[6:26, 6:26] = True

    m_otsu, _ = threshold_otsu(resp, fov_mask=fov)
    m_adap, _ = threshold_adaptive(resp, fov_mask=fov, params={"block_size": 7, "c": -0.05})
    m_dbl, _ = threshold_double(resp, low=0.2, high=0.7, fov_mask=fov)

    for m in (m_otsu, m_adap, m_dbl):
        assert m.dtype == bool
        assert not np.any(m & (~fov))
    assert np.array_equal(resp, resp_orig)

    cleaned = postprocess_mask(m_otsu, fov_mask=fov, params={"min_size": 5, "closing_radius": 1})
    assert cleaned.dtype == bool
    assert not np.any(cleaned & (~fov))


def test_dataset_evaluation_and_skeleton():
    gt = np.zeros((32, 32), dtype=bool)
    gt[15, 5:27] = True
    gt[8:24, 16] = True
    fov = np.ones((32, 32), dtype=bool)

    summary = evaluate_dataset([gt, gt], [gt, gt], [fov, fov], sample_ids=["a", "b"])
    assert summary["n_images"] == 2
    assert summary["mean"]["f1"] == 1.0
    assert summary["std"]["f1"] == 0.0
    assert summary["pooled"]["tp"] == 2 * int(np.sum(gt))

    skel = analyze_skeleton(gt, fov_mask=fov)
    assert skel["skeleton_length"] > 0
    assert skel["endpoints"] >= 4
    assert skel["branch_points"] >= 1
