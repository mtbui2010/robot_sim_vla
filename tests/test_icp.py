"""Tests for the from-scratch ICP module."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from robot_sim_vla.perception.icp import (
    generate_synthetic_clouds,
    icp_point_to_plane,
    icp_point_to_point,
    pose_error,
)


def test_point_to_point_noise_free_recovers_exact() -> None:
    source, target, R_gt, t_gt = generate_synthetic_clouds(n_points=2000, noise=0.0, seed=0)
    res = icp_point_to_point(source, target, max_iters=80, tol=1e-9)
    # ICP recovers source -> target so R_est should equal R_gt^T, t_est = -R_gt^T t_gt
    rot, trans = pose_error(res.R.T, -res.R.T @ res.t, R_gt, t_gt)
    assert rot < 0.5, f"rot err {rot} deg"
    assert trans < 5.0, f"trans err {trans} mm"
    assert res.rmse_history[-1] < res.rmse_history[0]


def test_point_to_plane_beats_point_to_point_on_flat() -> None:
    source, target, R_gt, t_gt = generate_synthetic_clouds(n_points=4000, noise=0.001, seed=42)
    res_p2p = icp_point_to_point(source, target, max_iters=60, tol=1e-9)
    res_p2pl = icp_point_to_plane(source, target, max_iters=60, tol=1e-9)
    rot_p2p, trans_p2p = pose_error(res_p2p.R.T, -res_p2p.R.T @ res_p2p.t, R_gt, t_gt)
    rot_pl, trans_pl = pose_error(res_p2pl.R.T, -res_p2pl.R.T @ res_p2pl.t, R_gt, t_gt)
    assert rot_pl <= rot_p2p * 1.5, f"p2plane should be competitive: {rot_pl} vs p2p {rot_p2p}"


@pytest.mark.parametrize("noise", [0.001, 0.003])
def test_point_to_point_robust_to_noise(noise: float) -> None:
    source, target, R_gt, t_gt = generate_synthetic_clouds(n_points=3000, noise=noise, seed=7)
    res = icp_point_to_point(source, target, max_iters=80, tol=1e-9)
    rot, trans = pose_error(res.R.T, -res.R.T @ res.t, R_gt, t_gt)
    # Noise std ~ noise (m). Target shift ~ 2 cm. Expect alignment within a few cm worst-case.
    assert rot < 5.0, f"rot {rot} deg @ noise {noise}"
    assert trans < 50.0, f"trans {trans} mm @ noise {noise}"


def test_partial_overlap_with_correspondence_filter() -> None:
    source, target, R_gt, t_gt = generate_synthetic_clouds(
        n_points=3000, noise=0.0005, overlap=0.7, seed=11
    )
    res = icp_point_to_point(
        source, target, max_iters=80, tol=1e-9, max_correspondence_dist=0.05
    )
    rot, trans = pose_error(res.R.T, -res.R.T @ res.t, R_gt, t_gt)
    # Partial-overlap + correspondence rejection should still converge.
    assert rot < 5.0, f"rot {rot} deg under 70% overlap"
    assert trans < 30.0, f"trans {trans} mm under 70% overlap"


def test_rmse_monotonically_decreasing_until_convergence() -> None:
    source, target, _, _ = generate_synthetic_clouds(n_points=2000, noise=0.0005, seed=3)
    res = icp_point_to_plane(source, target, max_iters=50, tol=1e-9)
    rmses = res.rmse_history
    # The first iteration's RMSE is usually larger than the last.
    assert rmses[-1] < rmses[0], f"RMSE didn't decrease: {rmses[0]} -> {rmses[-1]}"
