"""Tests for the from-scratch PnP solvers."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from robot_sim_vla.perception.pnp import (
    pnp_dlt,
    pnp_iterative,
    reprojection_rmse,
    synthetic_pnp_scene,
)


def _pose_error(R_est, t_est, R_gt, t_gt):
    R_err = R_gt.T @ R_est
    cos_theta = np.clip((np.trace(R_err) - 1.0) / 2.0, -1.0, 1.0)
    rot_deg = float(np.degrees(np.arccos(cos_theta)))
    trans_mm = float(np.linalg.norm(t_est - t_gt) * 1000.0)
    return rot_deg, trans_mm


def test_dlt_recovers_pose_noise_free() -> None:
    K, X, uv, R_gt, t_gt = synthetic_pnp_scene(n_points=30, pixel_noise=0.0, seed=0)
    R_est, t_est = pnp_dlt(K, X, uv)
    rot, trans = _pose_error(R_est, t_est, R_gt, t_gt)
    assert rot < 1e-3, f"DLT noise-free rot {rot} deg"
    assert trans < 1.0, f"DLT noise-free trans {trans} mm"


def test_iterative_recovers_pose_noise_free() -> None:
    K, X, uv, R_gt, t_gt = synthetic_pnp_scene(n_points=30, pixel_noise=0.0, seed=0)
    R_est, t_est = pnp_iterative(K, X, uv)
    rot, trans = _pose_error(R_est, t_est, R_gt, t_gt)
    assert rot < 1e-6, f"iterative noise-free rot {rot} deg"
    assert trans < 1e-3, f"iterative noise-free trans {trans} mm"


@pytest.mark.parametrize("noise", [0.3, 1.0])
def test_iterative_beats_dlt_under_noise(noise: float) -> None:
    rot_dlt, trans_dlt, rot_it, trans_it = [], [], [], []
    for seed in range(20):
        K, X, uv, R_gt, t_gt = synthetic_pnp_scene(n_points=30, pixel_noise=noise, seed=seed)
        Rd, td = pnp_dlt(K, X, uv)
        Ri, ti = pnp_iterative(K, X, uv)
        r_d, t_d = _pose_error(Rd, td, R_gt, t_gt)
        r_i, t_i = _pose_error(Ri, ti, R_gt, t_gt)
        rot_dlt.append(r_d); trans_dlt.append(t_d)
        rot_it.append(r_i); trans_it.append(t_i)

    mean_rot_dlt = np.mean(rot_dlt); mean_rot_it = np.mean(rot_it)
    # Iterative should be at least as good as DLT (typically much better).
    assert mean_rot_it <= mean_rot_dlt * 1.1, \
        f"iterative ({mean_rot_it:.3f}°) didn't beat DLT ({mean_rot_dlt:.3f}°) at noise {noise}"


def test_reprojection_rmse_close_to_noise_floor() -> None:
    K, X, uv, R_gt, t_gt = synthetic_pnp_scene(n_points=30, pixel_noise=0.5, seed=42)
    R_est, t_est = pnp_iterative(K, X, uv)
    rmse = reprojection_rmse(K, R_est, t_est, X, uv)
    # Should be near the per-axis noise std of 0.5 px (so total RMSE ~ √2 · 0.5 ≈ 0.7)
    assert rmse < 2.0, f"RMSE {rmse:.2f} px exceeds expected noise floor"
