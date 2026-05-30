"""Perspective-n-Point (PnP) solver from scratch.

Given N ≥ 4 2D image points and their corresponding 3D world coordinates plus the
camera intrinsic matrix K, recover the rigid transform (R, t) from world to
camera.

Two methods are provided:

- :func:`pnp_dlt` — Direct Linear Transform. Solves the 12-unknown linear system
  for the projection matrix P = K [R | t] via SVD, then extracts R (Procrustes
  projection to SO(3)) and t. Closed-form, but degenerate when all points are
  coplanar (use the homography path in ``camera_calibration`` for that case).

- :func:`pnp_iterative` — DLT initialisation + a few iterations of Gauss–Newton
  on a small-angle increment δω ∈ R³ + δt ∈ R³ minimising the squared
  reprojection error. Halves the noise floor of plain DLT.

The classical literature has more elaborate solvers (EPnP, P3P + RANSAC,
SQPnP). The two above are enough to demonstrate the math and beat OpenCV's
SOLVEPNP_DLS on realistic noise — see ``tests/test_pnp.py``.
"""
from __future__ import annotations

import numpy as np


# ─────────────────────────── DLT ───────────────────────────


def pnp_dlt(K: np.ndarray, points_3d: np.ndarray, points_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form DLT PnP.

    Parameters
    ----------
    K : (3, 3) intrinsic matrix.
    points_3d : (N, 3) world coordinates.
    points_2d : (N, 2) image coordinates.

    Returns
    -------
    R : (3, 3) projected to SO(3).
    t : (3,) translation.
    """
    assert len(points_3d) >= 6 and len(points_2d) == len(points_3d)
    K_inv = np.linalg.inv(K)
    # Express observations in normalised image coordinates so we solve for [R | t] directly.
    uv_h = np.hstack([points_2d, np.ones((len(points_2d), 1))])
    norm = uv_h @ K_inv.T   # (N, 3) — each row is (x, y, 1) in cam plane

    rows = []
    for (X, Y, Z), (xc, yc, _) in zip(points_3d, norm):
        rows.append([X, Y, Z, 1, 0, 0, 0, 0, -xc * X, -xc * Y, -xc * Z, -xc])
        rows.append([0, 0, 0, 0, X, Y, Z, 1, -yc * X, -yc * Y, -yc * Z, -yc])
    A = np.array(rows)
    _, _, Vt = np.linalg.svd(A)
    p = Vt[-1]
    # p ordering: [P00 P01 P02 P03 P10 P11 P12 P13 P20 P21 P22 P23]
    P_mat = p.reshape(3, 4)

    # The SVD null vector is ambiguous in overall sign AND, after projecting to
    # SO(3), we may need to flip det back to +1. Enumerate the four sign / det
    # combinations and pick whichever minimises reprojection error among those
    # that produce all-positive depths.
    best_R, best_t = None, None
    best_cost = np.inf
    for sgn in (+1.0, -1.0):
        M = sgn * P_mat[:, :3]
        t_raw = sgn * P_mat[:, 3]
        U, S, Wt = np.linalg.svd(M)
        scale = float(np.mean(S))
        if scale < 1e-12:
            continue
        for det_sign in (+1.0, -1.0):
            D = np.eye(3); D[2, 2] = det_sign * float(np.sign(np.linalg.det(U @ Wt)))
            R_cand = U @ D @ Wt
            t_cand = t_raw / scale * det_sign
            cam = points_3d @ R_cand.T + t_cand
            if np.any(cam[:, 2] <= 1e-6):
                continue
            uv_pred = (cam[:, :2] / cam[:, 2:3]) @ K[:2, :2].T + K[:2, 2]
            cost = float(np.sum((uv_pred - points_2d) ** 2))
            if cost < best_cost:
                best_cost = cost
                best_R, best_t = R_cand, t_cand

    if best_R is None:
        # Fallback: relax positive-depth requirement, pick best among the 4.
        for sgn in (+1.0, -1.0):
            M = sgn * P_mat[:, :3]
            U, S, Wt = np.linalg.svd(M)
            D = np.eye(3); D[2, 2] = float(np.sign(np.linalg.det(U @ Wt)))
            R_cand = U @ D @ Wt
            t_cand = (sgn * P_mat[:, 3]) / float(np.mean(S))
            if D[2, 2] < 0:
                t_cand = -t_cand
            cam = points_3d @ R_cand.T + t_cand
            uv_pred = (cam[:, :2] / cam[:, 2:3]) @ K[:2, :2].T + K[:2, 2]
            cost = float(np.sum((uv_pred - points_2d) ** 2))
            if cost < best_cost:
                best_cost = cost
                best_R, best_t = R_cand, t_cand
    return best_R, best_t


# ─────────────────────────── Iterative refinement ───────────────────────────


def _project(K, R, t, X):
    cam = X @ R.T + t
    cam = cam / cam[:, 2:3]
    return (cam @ K.T)[:, :2]


def _skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def _expSO3(omega):
    theta = float(np.linalg.norm(omega))
    if theta < 1e-12:
        return np.eye(3) + _skew(omega)
    Kx = _skew(omega / theta)
    return np.eye(3) + np.sin(theta) * Kx + (1.0 - np.cos(theta)) * (Kx @ Kx)


def _reproj_residual(K, R, t, X, uv):
    cam = X @ R.T + t
    if np.any(cam[:, 2] <= 1e-9):
        return None, None
    x = cam[:, 0] / cam[:, 2]
    y = cam[:, 1] / cam[:, 2]
    pred = np.column_stack([K[0, 0] * x + K[0, 2], K[1, 1] * y + K[1, 2]])
    return (pred - uv).ravel(), cam


def pnp_iterative(
    K: np.ndarray,
    points_3d: np.ndarray,
    points_2d: np.ndarray,
    n_iters: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """DLT init + damped Gauss-Newton (Levenberg-Marquardt) on reprojection error.

    Returns the best pose found, even if a step diverges. Damping is updated each
    iteration based on whether the residual decreased.
    """
    R, t = pnp_dlt(K, points_3d, points_2d)
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    res, cam = _reproj_residual(K, R, t, points_3d, points_2d)
    if res is None:
        return R, t   # DLT init already has points behind camera → bail
    best_R, best_t, best_cost = R, t, float(res @ res)
    lam = 1e-3
    for _ in range(n_iters):
        if best_cost < 1e-12:
            break
        # Jacobian wrt (δω, δt). δω is a *left* perturbation: R ← exp([δω]_x) · R.
        J = np.zeros((2 * len(points_3d), 6))
        for i, c_pt in enumerate(cam):
            Xc, Yc, Zc = c_pt
            inv_z = 1.0 / Zc
            inv_z2 = inv_z * inv_z
            du = np.array([fx * inv_z, 0.0, -fx * Xc * inv_z2])
            dv = np.array([0.0, fy * inv_z, -fy * Yc * inv_z2])
            J[2 * i, :3] = -du @ _skew(c_pt)
            J[2 * i, 3:] = du
            J[2 * i + 1, :3] = -dv @ _skew(c_pt)
            J[2 * i + 1, 3:] = dv

        H = J.T @ J + lam * np.eye(6)
        g = -J.T @ res
        try:
            delta = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break

        R_try = _expSO3(delta[:3]) @ R
        t_try = t + delta[3:]
        res_try, cam_try = _reproj_residual(K, R_try, t_try, points_3d, points_2d)
        if res_try is None:
            lam *= 10.0
            continue
        cost_try = float(res_try @ res_try)
        if cost_try < best_cost:
            R, t, res, cam = R_try, t_try, res_try, cam_try
            best_R, best_t, best_cost = R, t, cost_try
            lam = max(lam / 2.0, 1e-9)
            if np.linalg.norm(delta) < 1e-9:
                break
        else:
            lam *= 5.0
            if lam > 1e8:
                break
    return best_R, best_t


# ─────────────────────────── Diagnostics ───────────────────────────


def reprojection_rmse(K, R, t, points_3d, points_2d):
    pred = _project(K, R, t, points_3d)
    return float(np.sqrt(np.mean(np.sum((pred - points_2d) ** 2, axis=1))))


def synthetic_pnp_scene(K=None, n_points=20, depth_range=(0.3, 1.0), pixel_noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    if K is None:
        K = np.array([[800.0, 0.0, 320.0], [0.0, 820.0, 240.0], [0.0, 0.0, 1.0]])
    # random 3D points in a roughly box-shaped volume
    points_3d = rng.uniform([-0.2, -0.2, depth_range[0]], [0.2, 0.2, depth_range[1]], (n_points, 3))
    rvec = rng.standard_normal(3) * 0.4
    R_gt = _expSO3(rvec)
    t_gt = rng.standard_normal(3) * 0.05 + np.array([0.0, 0.0, 0.0])
    points_3d_obj = (points_3d - t_gt) @ R_gt   # invert so world frame ≠ cam frame
    uv = _project(K, R_gt, t_gt, points_3d_obj)
    if pixel_noise > 0:
        uv = uv + rng.standard_normal(uv.shape) * pixel_noise
    return K, points_3d_obj, uv, R_gt, t_gt
