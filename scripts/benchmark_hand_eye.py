"""Benchmark Tsai-Lenz vs Park-Martin under varying noise + sample size."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from robot_sim_vla.perception.hand_eye import (
    calibrate_park_martin,
    calibrate_tsai_lenz,
    generate_synthetic_pairs,
    transform_error,
)


def main() -> None:
    noises = [(0.0, 0.0), (0.05, 0.5), (0.1, 1.0), (0.5, 5.0), (1.0, 10.0)]
    n_motions_list = [4, 8, 12, 30]
    n_trials = 50

    print(f"\n{'noise (deg/mm)':>16} | {'N motions':>10} | {'Tsai rot (deg)':>15} | {'Park rot (deg)':>15} "
          f"| {'Tsai t (mm)':>13} | {'Park t (mm)':>13}")
    print("-" * 100)

    for (nr, nt) in noises:
        for n in n_motions_list:
            tsai_rot, tsai_t, park_rot, park_t = [], [], [], []
            for seed in range(n_trials):
                R_A, t_A, R_B, t_B, R_X, t_X = generate_synthetic_pairs(
                    n_motions=n, noise_rot_deg=nr, noise_trans_mm=nt, seed=seed
                )
                Rt, tt = calibrate_tsai_lenz(R_A, t_A, R_B, t_B)
                Rp, tp = calibrate_park_martin(R_A, t_A, R_B, t_B)
                et = transform_error(Rt, tt, R_X, t_X)
                ep = transform_error(Rp, tp, R_X, t_X)
                tsai_rot.append(et.rotation_deg); tsai_t.append(et.translation_mm)
                park_rot.append(ep.rotation_deg); park_t.append(ep.translation_mm)
            print(f"{nr:6.2f} / {nt:5.1f}  | {n:10d} | "
                  f"{np.mean(tsai_rot):8.4f}±{np.std(tsai_rot):5.3f} | "
                  f"{np.mean(park_rot):8.4f}±{np.std(park_rot):5.3f} | "
                  f"{np.mean(tsai_t):6.2f}±{np.std(tsai_t):4.1f} | "
                  f"{np.mean(park_t):6.2f}±{np.std(park_t):4.1f}")


if __name__ == "__main__":
    main()
