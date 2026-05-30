"""Camera intrinsic calibration from scratch (Zhang 2000).

Given a planar target (e.g. a checkerboard) imaged at N different orientations,
recover the camera's intrinsic matrix K and per-view extrinsics [R | t].

Pipeline (no OpenCV in the math — only for the optional reference comparison
in the test suite):

1. **Homography per view.** Each view yields a 2D→2D map between the
   target's plane coords (Z=0) and the image. A homography H is recovered via
   normalised DLT.
2. **K from homographies.** Each H gives two linear constraints on the
   symmetric matrix ω = (KKᵀ)⁻¹ (the image of the absolute conic). Stack
   constraints across views, solve by SVD, then Cholesky to extract K.
3. **Extrinsics per view.** With K known, decompose each H as
   K⁻¹ H = λ [r₁ | r₂ | t]; reconstruct r₃ = r₁ × r₂ and project the rotation
   columns to SO(3) via SVD.

This implementation is the linear (closed-form) part of Zhang's algorithm —
no nonlinear bundle-adjustment refinement — which is enough to demonstrate
the maths and gets within ~1% of cv2.calibrateCamera on noise-free data.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# ─────────────────────────── Homography (normalised DLT) ───────────────────────────


def _normalise(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Translate centroid to origin and scale so mean distance to origin is √2."""
    centroid = points.mean(axis=0)
    centred = points - centroid
    mean_dist = float(np.mean(np.linalg.norm(centred, axis=1)))
    if mean_dist < 1e-12:
        return points, np.eye(3)
    s = np.sqrt(2.0) / mean_dist
    T = np.array([[s, 0.0, -s * centroid[0]],
                  [0.0, s, -s * centroid[1]],
                  [0.0, 0.0, 1.0]])
    return (T @ np.hstack([points, np.ones((len(points), 1))]).T).T[:, :2], T


def homography_dlt(model_xy: np.ndarray, image_uv: np.ndarray) -> np.ndarray:
    """Recover the 3×3 homography from N≥4 plane→image correspondences via normalised DLT."""
    assert len(model_xy) >= 4 and len(model_xy) == len(image_uv)
    src, T_src = _normalise(model_xy)
    dst, T_dst = _normalise(image_uv)

    A = np.zeros((2 * len(src), 9))
    for i, ((x, y), (u, v)) in enumerate(zip(src, dst)):
        A[2 * i] = [-x, -y, -1, 0, 0, 0, u * x, u * y, u]
        A[2 * i + 1] = [0, 0, 0, -x, -y, -1, v * x, v * y, v]
    _, _, Vt = np.linalg.svd(A)
    H_norm = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(T_dst) @ H_norm @ T_src
    return H / H[2, 2]


# ─────────────────────────── K from a bundle of homographies (Zhang) ───────────────────────────


def _v_ij(H: np.ndarray, i: int, j: int) -> np.ndarray:
    """Zhang's row vector that expresses the constraint h_iᵀ ω h_j on b (the upper-tri ω)."""
    hi, hj = H[:, i], H[:, j]
    return np.array([
        hi[0] * hj[0],
        hi[0] * hj[1] + hi[1] * hj[0],
        hi[1] * hj[1],
        hi[2] * hj[0] + hi[0] * hj[2],
        hi[2] * hj[1] + hi[1] * hj[2],
        hi[2] * hj[2],
    ])


def K_from_homographies(Hs: list[np.ndarray]) -> np.ndarray:
    """Solve for K from N≥3 view homographies via Zhang's closed-form."""
    rows = []
    for H in Hs:
        rows.append(_v_ij(H, 0, 1))                        # h1ᵀ ω h2 = 0  (orthogonality)
        rows.append(_v_ij(H, 0, 0) - _v_ij(H, 1, 1))       # h1ᵀ ω h1 = h2ᵀ ω h2  (equal length)
    V = np.vstack(rows)
    _, _, Vt = np.linalg.svd(V)
    b = Vt[-1]                                              # [B11, B12, B22, B13, B23, B33]
    B = np.array([[b[0], b[1], b[3]],
                  [b[1], b[2], b[4]],
                  [b[3], b[4], b[5]]])

    # Algebraic closed-form for K (Zhang 2000, App. B). Robust against sign flips.
    v0 = (B[0, 1] * B[0, 2] - B[0, 0] * B[1, 2]) / (B[0, 0] * B[1, 1] - B[0, 1] ** 2)
    lam = B[2, 2] - (B[0, 2] ** 2 + v0 * (B[0, 1] * B[0, 2] - B[0, 0] * B[1, 2])) / B[0, 0]
    alpha = np.sqrt(lam / B[0, 0])
    beta = np.sqrt(lam * B[0, 0] / (B[0, 0] * B[1, 1] - B[0, 1] ** 2))
    gamma = -B[0, 1] * alpha**2 * beta / lam
    u0 = gamma * v0 / beta - B[0, 2] * alpha**2 / lam

    return np.array([[alpha, gamma, u0], [0.0, beta, v0], [0.0, 0.0, 1.0]])


# ─────────────────────────── Extrinsics per view ───────────────────────────


def extrinsics_from_H(K: np.ndarray, H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Recover (R, t) for a view from K and its homography H."""
    K_inv = np.linalg.inv(K)
    h1, h2, h3 = H[:, 0], H[:, 1], H[:, 2]
    lam = 1.0 / np.linalg.norm(K_inv @ h1)
    r1 = lam * (K_inv @ h1)
    r2 = lam * (K_inv @ h2)
    r3 = np.cross(r1, r2)
    t = lam * (K_inv @ h3)
    R_raw = np.column_stack([r1, r2, r3])
    # Project to SO(3) via Procrustes
    U, _, Vt = np.linalg.svd(R_raw)
    D = np.eye(3)
    D[2, 2] = float(np.sign(np.linalg.det(U @ Vt)))
    R = U @ D @ Vt
    return R, t


# ─────────────────────────── Public end-to-end calibration ───────────────────────────


@dataclass
class CalibrationResult:
    K: np.ndarray
    Rs: list[np.ndarray]
    ts: list[np.ndarray]


def calibrate_camera(model_xy: np.ndarray, image_uv_per_view: list[np.ndarray]) -> CalibrationResult:
    """Linear Zhang calibration from N planar views of a fixed target.

    Parameters
    ----------
    model_xy : (M, 2) array of target point coordinates in the plane (Z=0).
    image_uv_per_view : list of (M, 2) arrays — observed pixel coordinates per view.

    Returns
    -------
    CalibrationResult with K, per-view R and t.
    """
    Hs = [homography_dlt(model_xy, uv) for uv in image_uv_per_view]
    K = K_from_homographies(Hs)
    Rs, ts = [], []
    for H in Hs:
        R, t = extrinsics_from_H(K, H)
        Rs.append(R); ts.append(t)
    return CalibrationResult(K=K, Rs=Rs, ts=ts)


# ─────────────────────────── Synthetic data ───────────────────────────


def project(K: np.ndarray, R: np.ndarray, t: np.ndarray, points_3d: np.ndarray) -> np.ndarray:
    """Pinhole projection: (R | t) world → cam, then K cam → image."""
    cam = points_3d @ R.T + t
    cam = cam / cam[:, 2:3]
    return (cam @ K.T)[:, :2]


def make_checkerboard(rows: int = 7, cols: int = 9, size: float = 0.025) -> np.ndarray:
    """Return a (rows·cols, 2) grid of XY coords (Z=0) in metres."""
    xs, ys = np.meshgrid(np.arange(cols) * size, np.arange(rows) * size)
    return np.stack([xs.ravel(), ys.ravel()], axis=1)


def synthetic_calibration_scene(
    K_gt: np.ndarray | None = None,
    n_views: int = 12,
    pixel_noise: float = 0.0,
    seed: int = 0,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """Render synthetic checkerboard observations and return everything the test needs."""
    rng = np.random.default_rng(seed)
    if K_gt is None:
        K_gt = np.array([[800.0, 0.0, 320.0], [0.0, 820.0, 240.0], [0.0, 0.0, 1.0]])
    board_xy = make_checkerboard()
    board_xyz = np.hstack([board_xy, np.zeros((len(board_xy), 1))])

    image_uv_per_view = []
    extrinsics_gt = []
    for _ in range(n_views):
        # random orientation roughly facing the board, distance 30–60 cm
        rvec = rng.standard_normal(3) * 0.5
        theta = float(np.linalg.norm(rvec))
        if theta > 1e-9:
            K_skew = np.array([[0, -rvec[2], rvec[1]], [rvec[2], 0, -rvec[0]], [-rvec[1], rvec[0], 0]]) / theta
            R = np.eye(3) + np.sin(theta) * K_skew + (1 - np.cos(theta)) * K_skew @ K_skew
        else:
            R = np.eye(3)
        t = np.array([rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1), rng.uniform(0.3, 0.6)])
        extrinsics_gt.append((R, t))
        uv = project(K_gt, R, t, board_xyz)
        if pixel_noise > 0:
            uv = uv + rng.standard_normal(uv.shape) * pixel_noise
        image_uv_per_view.append(uv)
    return board_xy, image_uv_per_view, K_gt, extrinsics_gt
