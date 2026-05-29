"""Validate Tsai–Lenz and Park–Martin against the ground-truth transform and cv2."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from robot_sim_vla.perception.hand_eye import (
    calibrate_park_martin,
    calibrate_tsai_lenz,
    generate_synthetic_pairs,
    transform_error,
)


def _run(noise_rot_deg: float, noise_trans_mm: float, n_motions: int, seed: int):
    R_A, t_A, R_B, t_B, R_X_gt, t_X_gt = generate_synthetic_pairs(
        n_motions=n_motions,
        noise_rot_deg=noise_rot_deg,
        noise_trans_mm=noise_trans_mm,
        seed=seed,
    )
    return R_A, t_A, R_B, t_B, R_X_gt, t_X_gt


@pytest.mark.parametrize("solver", [calibrate_tsai_lenz, calibrate_park_martin])
def test_noise_free_is_exact(solver) -> None:
    R_A, t_A, R_B, t_B, R_X, t_X = _run(noise_rot_deg=0.0, noise_trans_mm=0.0, n_motions=8, seed=0)
    R_est, t_est = solver(R_A, t_A, R_B, t_B)
    err = transform_error(R_est, t_est, R_X, t_X)
    assert err.rotation_deg < 1e-6, f"rotation error {err.rotation_deg} deg"
    assert err.translation_mm < 1e-3, f"translation error {err.translation_mm} mm"


@pytest.mark.parametrize("solver", [calibrate_tsai_lenz, calibrate_park_martin])
def test_realistic_noise(solver) -> None:
    R_A, t_A, R_B, t_B, R_X, t_X = _run(noise_rot_deg=0.1, noise_trans_mm=1.0, n_motions=12, seed=0)
    R_est, t_est = solver(R_A, t_A, R_B, t_B)
    err = transform_error(R_est, t_est, R_X, t_X)
    # 0.1 deg rotation + 1 mm translation noise on each pair → expect sub-deg, sub-cm.
    assert err.rotation_deg < 1.0, f"rotation {err.rotation_deg} deg too high"
    assert err.translation_mm < 10.0, f"translation {err.translation_mm} mm too high"


def test_solvers_agree() -> None:
    """Our two from-scratch solvers should land near the ground truth and near each other."""
    R_A, t_A, R_B, t_B, R_X, t_X = _run(noise_rot_deg=0.1, noise_trans_mm=1.0, n_motions=12, seed=42)
    R_t, t_t = calibrate_tsai_lenz(R_A, t_A, R_B, t_B)
    R_p, t_p = calibrate_park_martin(R_A, t_A, R_B, t_B)

    err_t = transform_error(R_t, t_t, R_X, t_X)
    err_p = transform_error(R_p, t_p, R_X, t_X)
    assert err_t.rotation_deg < 5.0
    assert err_p.rotation_deg < 5.0

    # Solvers should also agree with each other.
    cross = transform_error(R_t, t_t, R_p, t_p)
    assert cross.rotation_deg < 5.0, f"solvers disagree by {cross.rotation_deg} deg"
