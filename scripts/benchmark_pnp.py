"""Benchmark PnP-DLT vs PnP-iterative across pixel-noise levels and point counts."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from robot_sim_vla.perception.pnp import (
    pnp_dlt,
    pnp_iterative,
    reprojection_rmse,
    synthetic_pnp_scene,
)


def _pose_err(R_est, t_est, R_gt, t_gt):
    R_err = R_gt.T @ R_est
    cos_theta = np.clip((np.trace(R_err) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta))), float(np.linalg.norm(t_est - t_gt) * 1000)


def main() -> None:
    noises = [0.0, 0.3, 1.0, 3.0]
    n_points_list = [6, 12, 30, 100]
    n_trials = 50

    print(f"\n{'noise (px)':>10} | {'N pts':>5} | "
          f"{'DLT rot (deg)':>15} | {'iter rot (deg)':>15} | "
          f"{'DLT t (mm)':>12} | {'iter t (mm)':>12} | "
          f"{'iter RMSE (px)':>15}")
    print("-" * 110)

    for noise in noises:
        for n in n_points_list:
            dlt_rot, dlt_t, it_rot, it_t, rmses = [], [], [], [], []
            for seed in range(n_trials):
                K, X, uv, R_gt, t_gt = synthetic_pnp_scene(
                    n_points=n, pixel_noise=noise, seed=seed
                )
                Rd, td = pnp_dlt(K, X, uv)
                Ri, ti = pnp_iterative(K, X, uv)
                r_d, t_d = _pose_err(Rd, td, R_gt, t_gt)
                r_i, t_i = _pose_err(Ri, ti, R_gt, t_gt)
                dlt_rot.append(r_d); dlt_t.append(t_d)
                it_rot.append(r_i); it_t.append(t_i)
                rmses.append(reprojection_rmse(K, Ri, ti, X, uv))
            print(f"{noise:8.2f}  | {n:5d} | "
                  f"{np.mean(dlt_rot):7.4f}±{np.std(dlt_rot):5.3f} | "
                  f"{np.mean(it_rot):7.4f}±{np.std(it_rot):5.3f} | "
                  f"{np.mean(dlt_t):5.2f}±{np.std(dlt_t):4.1f} | "
                  f"{np.mean(it_t):5.2f}±{np.std(it_t):4.1f} | "
                  f"{np.mean(rmses):7.3f}±{np.std(rmses):4.2f}")


if __name__ == "__main__":
    main()
