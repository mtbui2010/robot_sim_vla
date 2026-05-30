"""Benchmark point-to-point vs point-to-plane ICP across noise + overlap + init offset."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from robot_sim_vla.perception.icp import (
    generate_synthetic_clouds,
    icp_point_to_plane,
    icp_point_to_point,
    pose_error,
    _expSO3,
)


def main() -> None:
    noises = [0.0, 0.001, 0.003]      # metres
    overlaps = [1.0, 0.7]
    init_rot_deg = [0.0, 5.0, 15.0]   # initial rotation perturbation
    n_trials = 20

    print(f"\n{'noise (mm)':>10} | {'overlap':>7} | {'init rot':>8} | "
          f"{'p2p rot (deg)':>13} | {'p2pl rot (deg)':>14} | "
          f"{'p2p t (mm)':>10} | {'p2pl t (mm)':>11} | "
          f"{'p2p iters':>9} | {'p2pl iters':>10}")
    print("-" * 130)

    rng_outer = np.random.default_rng(0)
    for noise in noises:
        for overlap in overlaps:
            for init_rot in init_rot_deg:
                rot_p2p, rot_pl, t_p2p, t_pl, it_p2p, it_pl = [], [], [], [], [], []
                for seed in range(n_trials):
                    source, target, R_gt, t_gt = generate_synthetic_clouds(
                        n_points=3000, noise=noise, overlap=overlap, seed=seed
                    )
                    # Perturb initial guess by init_rot degrees about a random axis.
                    if init_rot > 0:
                        axis = rng_outer.standard_normal(3); axis /= np.linalg.norm(axis)
                        R_init = _expSO3(axis * np.radians(init_rot)).T   # apply opposite
                        t_init = np.zeros(3)
                    else:
                        R_init = np.eye(3); t_init = np.zeros(3)

                    r1 = icp_point_to_point(
                        source, target, R_init=R_init, t_init=t_init,
                        max_iters=80, tol=1e-9, max_correspondence_dist=0.1,
                    )
                    r2 = icp_point_to_plane(
                        source, target, R_init=R_init, t_init=t_init,
                        max_iters=80, tol=1e-9, max_correspondence_dist=0.1,
                    )
                    rp, tp = pose_error(r1.R.T, -r1.R.T @ r1.t, R_gt, t_gt)
                    rpl, tpl = pose_error(r2.R.T, -r2.R.T @ r2.t, R_gt, t_gt)
                    rot_p2p.append(rp); rot_pl.append(rpl)
                    t_p2p.append(tp); t_pl.append(tpl)
                    it_p2p.append(r1.n_iters); it_pl.append(r2.n_iters)

                print(f"{noise * 1000:7.2f}   | {overlap:7.2f} | {init_rot:7.1f}° | "
                      f"{np.mean(rot_p2p):6.3f}±{np.std(rot_p2p):4.2f} | "
                      f"{np.mean(rot_pl):6.3f}±{np.std(rot_pl):4.2f} | "
                      f"{np.mean(t_p2p):5.2f}±{np.std(t_p2p):4.2f} | "
                      f"{np.mean(t_pl):5.2f}±{np.std(t_pl):4.2f} | "
                      f"{np.mean(it_p2p):6.1f}    | {np.mean(it_pl):6.1f}")


if __name__ == "__main__":
    main()
