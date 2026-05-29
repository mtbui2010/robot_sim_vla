"""Hand–eye calibration from scratch — Tsai–Lenz (1989) and Park–Martin (1994).

The hand–eye problem (eye-in-hand mount): we have N rigid-body motions of the
robot end-effector A_i and the camera B_i (computed e.g. from calibration-board
detections between robot poses). The unknown rigid transform X maps the camera
frame to the end-effector frame and satisfies

        A_i · X = X · B_i      for all i.

Equivalently for rotations and translations:

        R_A · R_X = R_X · R_B
        R_A · t_X + t_A = R_X · t_B + t_X

Both classical solvers decouple rotation from translation. After solving for R_X,
t_X is recovered from a linear least-squares problem in the second equation.

References
----------
- Tsai, R. Y. and Lenz, R. K. (1989). "A new technique for fully autonomous and
  efficient 3D robotics hand/eye calibration." IEEE TRA.
- Park, F. C. and Martin, B. J. (1994). "Robot sensor calibration: solving
  AX=XB on the Euclidean group." IEEE TRA.

This module implements both, with the same interface, in pure NumPy. Verified
against ``cv2.calibrateHandEye`` in ``tests/test_hand_eye.py``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ───────────────────── Rotation utilities ─────────────────────


def _skew(v: np.ndarray) -> np.ndarray:
    """Skew-symmetric matrix [v]_x with v×u = [v]_x · u."""
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def _logSO3(R: np.ndarray) -> np.ndarray:
    """Inverse Rodrigues — return ω∈R^3 with ‖ω‖=θ such that exp([ω]_x) = R."""
    cos_theta = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    theta = float(np.arccos(cos_theta))
    if theta < 1e-9:
        # near identity: use the linearised form to retain numerical stability
        return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) * 0.5
    s = 2.0 * np.sin(theta)
    return theta * np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]
    ) / s


def _expSO3(omega: np.ndarray) -> np.ndarray:
    """Rodrigues — exp([omega]_x)."""
    theta = float(np.linalg.norm(omega))
    if theta < 1e-12:
        return np.eye(3) + _skew(omega)
    K = _skew(omega / theta)
    return np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


# ───────────────────── Tsai–Lenz ─────────────────────


def _tsai_P(R: np.ndarray) -> np.ndarray:
    """Tsai's modified Rodrigues vector  P = 2·sin(θ/2)·k  with k the unit axis."""
    omega = _logSO3(R)
    theta = float(np.linalg.norm(omega))
    if theta < 1e-12:
        return np.zeros(3)
    return 2.0 * np.sin(theta / 2.0) * (omega / theta)


def _tsai_R_from_P(P: np.ndarray) -> np.ndarray:
    """Recover R from Tsai's modified Rodrigues vector  P = 2·sin(θ/2)·k.

    |P|² = 4 sin²(θ/2)  ⇒  cos(θ/2) = ½·sqrt(4 − |P|²).
    Then R = (1 − |P|²/2) I + ½ ( P P^T + sqrt(4 − |P|²) [P]_x ).
    """
    P = np.asarray(P, dtype=float)
    n2 = float(P @ P)
    coef = float(np.sqrt(max(4.0 - n2, 0.0)))
    return (1.0 - n2 / 2.0) * np.eye(3) + 0.5 * (np.outer(P, P) + coef * _skew(P))


def calibrate_tsai_lenz(
    R_A: np.ndarray, t_A: np.ndarray, R_B: np.ndarray, t_B: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Tsai–Lenz hand–eye solver (Procrustes formulation).

    Parameters
    ----------
    R_A, R_B : (N, 3, 3) arrays of relative rotations.
    t_A, t_B : (N, 3)  arrays of relative translations.

    Returns
    -------
    R_X, t_X : the hand–eye rigid transform.

    Notes
    -----
    From the AX = XB constraint and the fact that conjugate rotations share the
    same angle, Tsai's modified Rodrigues vectors satisfy ``P_a = R_X · P_b``
    pair-wise. Stacking N such constraints gives an orthogonal Procrustes
    problem solved with SVD; the closest rotation in SO(3) is the answer.

    Park–Martin is the exact same idea using log-vectors instead of
    ``2 sin(θ/2)·k`` — equivalent up to a smooth re-parameterisation. We keep
    both as a worked-out example of the relationship between common solvers.
    """
    W = np.zeros((3, 3))
    for Ra, Rb in zip(R_A, R_B):
        Pa = _tsai_P(Ra)
        Pb = _tsai_P(Rb)
        W += np.outer(Pa, Pb)
    U, _, Vt = np.linalg.svd(W)
    D = np.eye(3)
    D[2, 2] = float(np.sign(np.linalg.det(U @ Vt)))
    R_X = U @ D @ Vt

    # Step 2: translation. (R_A - I) · t_X = R_X · t_B - t_A
    A_blocks, b_blocks = [], []
    I3 = np.eye(3)
    for Ra, ta, tb in zip(R_A, t_A, t_B):
        A_blocks.append(Ra - I3)
        b_blocks.append(R_X @ tb - ta)
    A_mat = np.vstack(A_blocks)
    b_vec = np.concatenate(b_blocks)
    t_X, *_ = np.linalg.lstsq(A_mat, b_vec, rcond=None)
    return R_X, t_X


# ───────────────────── Park–Martin ─────────────────────


def calibrate_park_martin(
    R_A: np.ndarray, t_A: np.ndarray, R_B: np.ndarray, t_B: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Park–Martin hand–eye solver via Lie-algebra least squares.

    Solves
        Σ_i ‖ logSO3(R_A_i) − R_X · logSO3(R_B_i) ‖²  → R_X = M_yx · M_xx^(-1/2)

    where M_xx = Σ log(R_B) log(R_B)^T and M_yx = Σ log(R_A) log(R_B)^T.
    """
    M_xx = np.zeros((3, 3))
    M_yx = np.zeros((3, 3))
    for Ra, Rb in zip(R_A, R_B):
        a = _logSO3(Ra)
        b = _logSO3(Rb)
        M_xx += np.outer(b, b)
        M_yx += np.outer(a, b)
    # Closed-form  R_X = M_yx · (M_xx^T M_xx)^(-1/2)  · sign(det) adjustment.
    U, S, Vt = np.linalg.svd(M_xx)
    # symmetric matrix square-root inverse
    inv_sqrt_xx = U @ np.diag(1.0 / np.sqrt(np.maximum(S, 1e-12))) @ Vt
    M = M_yx @ inv_sqrt_xx
    # project M back to SO(3) via SVD (Procrustes)
    U2, _, Vt2 = np.linalg.svd(M)
    D = np.eye(3)
    D[2, 2] = float(np.sign(np.linalg.det(U2 @ Vt2)))
    R_X = U2 @ D @ Vt2

    # Translation: same linear system as Tsai
    A_blocks, b_blocks = [], []
    I3 = np.eye(3)
    for Ra, ta, tb in zip(R_A, t_A, t_B):
        A_blocks.append(Ra - I3)
        b_blocks.append(R_X @ tb - ta)
    A_mat = np.vstack(A_blocks)
    b_vec = np.concatenate(b_blocks)
    t_X, *_ = np.linalg.lstsq(A_mat, b_vec, rcond=None)
    return R_X, t_X


# ───────────────────── Synthetic data + errors ─────────────────────


@dataclass
class HandEyeError:
    """Rotation error (deg) and translation error (mm) between two SE(3) transforms."""

    rotation_deg: float
    translation_mm: float


def transform_error(R_est: np.ndarray, t_est: np.ndarray,
                    R_gt: np.ndarray, t_gt: np.ndarray) -> HandEyeError:
    R_err = R_gt.T @ R_est
    cos_theta = np.clip((np.trace(R_err) - 1.0) / 2.0, -1.0, 1.0)
    theta = float(np.degrees(np.arccos(cos_theta)))
    t_err = float(np.linalg.norm(t_est - t_gt) * 1000.0)
    return HandEyeError(rotation_deg=theta, translation_mm=t_err)


def generate_synthetic_pairs(
    n_motions: int = 12,
    R_X_gt: np.ndarray | None = None,
    t_X_gt: np.ndarray | None = None,
    noise_rot_deg: float = 0.1,
    noise_trans_mm: float = 1.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic AX=XB pairs around a chosen ground-truth transform X.

    Returns
    -------
    R_A, t_A : (N, 3, 3), (N, 3) noisy robot motions.
    R_B, t_B : (N, 3, 3), (N, 3) noisy camera motions consistent with X.
    R_X_gt, t_X_gt : the ground-truth hand–eye transform (so the caller can score).
    """
    rng = np.random.default_rng(seed)
    if R_X_gt is None:
        R_X_gt = _expSO3(rng.standard_normal(3) * 0.3)
    if t_X_gt is None:
        t_X_gt = rng.standard_normal(3) * 0.05

    R_A_list, t_A_list, R_B_list, t_B_list = [], [], [], []
    for _ in range(n_motions):
        R_A = _expSO3(rng.standard_normal(3) * 0.4)
        t_A = rng.standard_normal(3) * 0.1
        # consistent camera motion: B = X^-1 · A · X
        R_B = R_X_gt.T @ R_A @ R_X_gt
        t_B = R_X_gt.T @ (R_A @ t_X_gt + t_A - t_X_gt)
        # additive noise
        R_A_n = _expSO3(rng.standard_normal(3) * np.radians(noise_rot_deg)) @ R_A
        R_B_n = _expSO3(rng.standard_normal(3) * np.radians(noise_rot_deg)) @ R_B
        t_A_n = t_A + rng.standard_normal(3) * (noise_trans_mm / 1000.0)
        t_B_n = t_B + rng.standard_normal(3) * (noise_trans_mm / 1000.0)
        R_A_list.append(R_A_n); t_A_list.append(t_A_n)
        R_B_list.append(R_B_n); t_B_list.append(t_B_n)

    return (
        np.stack(R_A_list), np.stack(t_A_list),
        np.stack(R_B_list), np.stack(t_B_list),
        R_X_gt, t_X_gt,
    )
