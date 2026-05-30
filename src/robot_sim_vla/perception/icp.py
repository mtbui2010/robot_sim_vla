"""Iterative Closest Point (ICP) for rigid point-cloud registration from scratch.

Given a `source` cloud and a `target` cloud (both `(N_i, 3)` arrays — N_source
may differ from N_target), recover the rigid transform T = (R, t) ∈ SE(3)
such that ``T · source`` aligns with ``target``.

Two variants are provided:

- :func:`icp_point_to_point` — Besl & McKay (1992). At each iteration:
  1. For every source point, find the *nearest* target point (kd-tree look-up).
  2. Solve the closed-form Procrustes problem on the matched pairs
     (subtract centroids, SVD on the cross-covariance, project to SO(3)).
  3. Apply the increment to T and iterate until convergence.

- :func:`icp_point_to_plane` — Chen & Medioni (1992). Instead of minimising
  ‖R·p + t − q‖², minimise ‖(R·p + t − q) · n‖² where ``n`` is the target's
  surface normal at the matched point. Each step linearises the increment
  on the manifold via small-angle ``δω ∈ R³`` and solves the resulting 6×6
  normal equations. Converges faster and is much more accurate on flat /
  near-flat surfaces.

Returns the (R, t) found and per-iteration statistics so the caller can plot
convergence.

All distances are computed with :class:`scipy.spatial.cKDTree` — the only
non-NumPy dependency in the file.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree


# ─────────────────────────── small SO(3) helpers ───────────────────────────


def _skew(v: np.ndarray) -> np.ndarray:
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def _expSO3(omega: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(omega))
    if theta < 1e-12:
        return np.eye(3) + _skew(omega)
    K = _skew(omega / theta)
    return np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


# ─────────────────────────── Point-to-point ICP ───────────────────────────


@dataclass
class ICPResult:
    R: np.ndarray
    t: np.ndarray
    converged: bool
    n_iters: int
    rmse_history: list[float] = field(default_factory=list)


def _procrustes_rigid(src: np.ndarray, tgt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form ‖R·src_i + t − tgt_i‖² minimiser (Kabsch-Umeyama)."""
    src_c = src.mean(axis=0)
    tgt_c = tgt.mean(axis=0)
    H = (src - src_c).T @ (tgt - tgt_c)
    U, _, Vt = np.linalg.svd(H)
    D = np.eye(3); D[2, 2] = float(np.sign(np.linalg.det(Vt.T @ U.T)))
    R = Vt.T @ D @ U.T
    t = tgt_c - R @ src_c
    return R, t


def icp_point_to_point(
    source: np.ndarray,
    target: np.ndarray,
    R_init: np.ndarray | None = None,
    t_init: np.ndarray | None = None,
    max_iters: int = 50,
    tol: float = 1e-6,
    max_correspondence_dist: float | None = None,
) -> ICPResult:
    """Besl–McKay point-to-point ICP.

    Parameters
    ----------
    source, target : (N, 3) float arrays. `source` is the moving cloud.
    R_init, t_init : optional initial guess; defaults to identity.
    max_iters : per-step Procrustes iterations.
    tol : RMSE-change tolerance for early stopping.
    max_correspondence_dist : optional reject-distance for nearest-neighbour
        matches (set to e.g. the bounding-box diagonal × 0.05 for outlier
        robustness; ``None`` keeps every match).

    Returns
    -------
    :class:`ICPResult` with the final (R, t), convergence flag, iter count
    and the RMSE history (one entry per iteration).
    """
    R = np.eye(3) if R_init is None else np.array(R_init, dtype=float).copy()
    t = np.zeros(3) if t_init is None else np.array(t_init, dtype=float).copy()
    tgt_tree = cKDTree(target)
    rmse_hist: list[float] = []
    prev_rmse = np.inf
    converged = False
    for k in range(max_iters):
        transformed = source @ R.T + t
        dists, idx = tgt_tree.query(transformed, k=1)
        if max_correspondence_dist is not None:
            mask = dists < max_correspondence_dist
            if mask.sum() < 4:
                break
            src_m, tgt_m = transformed[mask], target[idx[mask]]
        else:
            src_m, tgt_m = transformed, target[idx]
        rmse = float(np.sqrt(np.mean(np.sum((src_m - tgt_m) ** 2, axis=1))))
        rmse_hist.append(rmse)
        if abs(prev_rmse - rmse) < tol:
            converged = True
            break
        prev_rmse = rmse
        # Compose increment R_inc, t_inc with current (R, t).
        R_inc, t_inc = _procrustes_rigid(src_m, tgt_m)
        R = R_inc @ R
        t = R_inc @ t + t_inc
    return ICPResult(R=R, t=t, converged=converged, n_iters=k + 1, rmse_history=rmse_hist)


# ─────────────────────────── Point-to-plane ICP ───────────────────────────


def estimate_normals(points: np.ndarray, k: int = 16) -> np.ndarray:
    """Per-point normal via local-neighbourhood PCA (smallest-eigenvector axis)."""
    tree = cKDTree(points)
    _, idx = tree.query(points, k=min(k, len(points)))
    normals = np.zeros_like(points)
    for i, neigh in enumerate(idx):
        nb = points[neigh]
        nb = nb - nb.mean(axis=0)
        C = nb.T @ nb
        _, vecs = np.linalg.eigh(C)
        normals[i] = vecs[:, 0]
    # Orient consistently: flip normals that point away from the cloud centroid.
    centroid = points.mean(axis=0)
    flip = (normals * (centroid - points)).sum(axis=1) < 0
    normals[flip] *= -1.0
    return normals


def icp_point_to_plane(
    source: np.ndarray,
    target: np.ndarray,
    target_normals: np.ndarray | None = None,
    R_init: np.ndarray | None = None,
    t_init: np.ndarray | None = None,
    max_iters: int = 50,
    tol: float = 1e-7,
    max_correspondence_dist: float | None = None,
) -> ICPResult:
    """Chen–Medioni point-to-plane ICP.

    Linearises the rigid increment as ``T_δ ≈ I + [δω]_x`` so the per-step
    objective is a 6-variable linear least squares on the residual
    ``r_i = ((R p_i + t − q_i) · n_i)``. Six iterations typically suffice
    for sub-millimetre alignment on real point clouds.
    """
    R = np.eye(3) if R_init is None else np.array(R_init, dtype=float).copy()
    t = np.zeros(3) if t_init is None else np.array(t_init, dtype=float).copy()
    if target_normals is None:
        target_normals = estimate_normals(target)
    tgt_tree = cKDTree(target)
    rmse_hist: list[float] = []
    prev_rmse = np.inf
    converged = False

    for k in range(max_iters):
        transformed = source @ R.T + t
        dists, idx = tgt_tree.query(transformed, k=1)
        if max_correspondence_dist is not None:
            mask = dists < max_correspondence_dist
            if mask.sum() < 6:
                break
            src_m = transformed[mask]
            tgt_m = target[idx[mask]]
            n_m = target_normals[idx[mask]]
        else:
            src_m = transformed
            tgt_m = target[idx]
            n_m = target_normals[idx]

        residual = ((src_m - tgt_m) * n_m).sum(axis=1)  # (M,)
        rmse = float(np.sqrt(np.mean(residual ** 2)))
        rmse_hist.append(rmse)
        if abs(prev_rmse - rmse) < tol:
            converged = True
            break
        prev_rmse = rmse

        # Jacobian rows: [ (p_i × n_i) , n_i ]   (left-perturbation linearisation)
        cross = np.cross(src_m, n_m)        # (M, 3)
        J = np.hstack([cross, n_m])           # (M, 6)
        delta, *_ = np.linalg.lstsq(J, -residual, rcond=None)
        omega = delta[:3]
        dt = delta[3:]
        R_inc = _expSO3(omega)
        R = R_inc @ R
        t = R_inc @ t + dt

    return ICPResult(R=R, t=t, converged=converged, n_iters=k + 1, rmse_history=rmse_hist)


# ─────────────────────────── Synthetic data + errors ───────────────────────────


def generate_synthetic_clouds(
    n_points: int = 2000,
    R_gt: np.ndarray | None = None,
    t_gt: np.ndarray | None = None,
    noise: float = 0.0,
    overlap: float = 1.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample a unit-cube surface, then make `source` = T · target + noise (+ optional drop)."""
    rng = np.random.default_rng(seed)
    # Sample points roughly on the surface of a 0.3 m cube — six faces.
    half = 0.15
    face_indices = rng.integers(0, 6, size=n_points)
    coords = rng.uniform(-half, half, size=(n_points, 2))
    target = np.zeros((n_points, 3))
    for i in range(n_points):
        a, b = coords[i]
        axis = face_indices[i]
        if axis == 0: target[i] = [+half, a, b]
        elif axis == 1: target[i] = [-half, a, b]
        elif axis == 2: target[i] = [a, +half, b]
        elif axis == 3: target[i] = [a, -half, b]
        elif axis == 4: target[i] = [a, b, +half]
        else:          target[i] = [a, b, -half]

    if R_gt is None:
        R_gt = _expSO3(rng.standard_normal(3) * 0.2)   # ~10 deg rotation
    if t_gt is None:
        t_gt = rng.standard_normal(3) * 0.02            # 2 cm shift

    source_clean = (R_gt @ target.T).T + t_gt
    if noise > 0:
        source_clean = source_clean + rng.standard_normal(source_clean.shape) * noise

    if overlap < 1.0:
        keep = int(len(source_clean) * overlap)
        # Drop the last (1−overlap) fraction along x to simulate partial overlap.
        order = np.argsort(source_clean[:, 0])
        source = source_clean[order][:keep]
    else:
        source = source_clean
    return source, target, R_gt, t_gt


def pose_error(R_est: np.ndarray, t_est: np.ndarray, R_gt: np.ndarray, t_gt: np.ndarray) -> tuple[float, float]:
    """(rotation error in degrees, translation error in mm)."""
    R_err = R_gt.T @ R_est
    cos_theta = np.clip((np.trace(R_err) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta))), float(np.linalg.norm(t_est - t_gt) * 1000.0)
