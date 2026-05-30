"""Tests for the from-scratch camera calibration module."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from robot_sim_vla.perception.camera_calibration import (
    calibrate_camera,
    homography_dlt,
    project,
    synthetic_calibration_scene,
)


def _K_err(K_est: np.ndarray, K_gt: np.ndarray) -> dict:
    return {
        "fx_pct": abs(K_est[0, 0] - K_gt[0, 0]) / K_gt[0, 0] * 100,
        "fy_pct": abs(K_est[1, 1] - K_gt[1, 1]) / K_gt[1, 1] * 100,
        "cx_px": abs(K_est[0, 2] - K_gt[0, 2]),
        "cy_px": abs(K_est[1, 2] - K_gt[1, 2]),
    }


def test_homography_recovers_exact_noise_free() -> None:
    model = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [2, 2], [0.5, 1.5]], dtype=float)
    # build a known homography and apply it
    H_gt = np.array([[1.2, 0.3, 100], [0.1, 1.1, 50], [0.001, 0.0005, 1.0]])
    src_h = np.hstack([model, np.ones((len(model), 1))])
    dst = (H_gt @ src_h.T).T
    image = dst[:, :2] / dst[:, 2:]
    H_est = homography_dlt(model, image)
    # normalise so H_est[2,2] = 1 (already done inside)
    err = float(np.linalg.norm(H_est - H_gt))
    assert err < 1e-6, f"homography reconstruction error {err}"


def test_calibration_noise_free_close_to_truth() -> None:
    model, image_per_view, K_gt, _ = synthetic_calibration_scene(n_views=15, pixel_noise=0.0)
    result = calibrate_camera(model, image_per_view)
    err = _K_err(result.K, K_gt)
    assert err["fx_pct"] < 0.5, f"fx off by {err['fx_pct']:.3f}%"
    assert err["fy_pct"] < 0.5, f"fy off by {err['fy_pct']:.3f}%"
    assert err["cx_px"] < 2.0, f"cx off by {err['cx_px']:.2f} px"
    assert err["cy_px"] < 2.0, f"cy off by {err['cy_px']:.2f} px"


@pytest.mark.parametrize("pixel_noise", [0.1, 0.5])
def test_calibration_realistic_noise(pixel_noise: float) -> None:
    model, image_per_view, K_gt, _ = synthetic_calibration_scene(n_views=15, pixel_noise=pixel_noise)
    result = calibrate_camera(model, image_per_view)
    err = _K_err(result.K, K_gt)
    # Sub-1% intrinsic error at sub-pixel detection noise — generous bound here.
    assert err["fx_pct"] < 3.0, f"fx off by {err['fx_pct']:.3f}% at noise {pixel_noise}"
    assert err["fy_pct"] < 3.0, f"fy off by {err['fy_pct']:.3f}% at noise {pixel_noise}"


def test_extrinsics_reproject_close_to_observations() -> None:
    model, image_per_view, K_gt, ext_gt = synthetic_calibration_scene(n_views=12, pixel_noise=0.3)
    result = calibrate_camera(model, image_per_view)
    board_xyz = np.hstack([model, np.zeros((len(model), 1))])
    rmses = []
    for R, t, uv in zip(result.Rs, result.ts, image_per_view):
        pred = project(result.K, R, t, board_xyz)
        rmse = float(np.sqrt(np.mean(np.sum((pred - uv) ** 2, axis=1))))
        rmses.append(rmse)
    # Mean reprojection RMSE should be close to the noise floor.
    assert np.mean(rmses) < 5.0, f"mean reproj RMSE {np.mean(rmses):.2f} px"
