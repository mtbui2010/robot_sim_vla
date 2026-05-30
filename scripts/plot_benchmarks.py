"""Generate matplotlib plots from the from-scratch CV benchmark data.

Re-runs the three benchmark sweeps (hand-eye, PnP, ICP) and writes PNG figures
under docs/figures/.  These plots are embedded in the README so the
portfolio reader sees the error scaling at a glance.

Run from the `openvla-oft` conda env:
    conda run -n openvla-oft python scripts/plot_benchmarks.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

FIG_DIR = REPO / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


# ───────────────────────────────────── Hand-eye ─────────────────────────────────────


def plot_hand_eye() -> None:
    from robot_sim_vla.perception.hand_eye import (
        calibrate_park_martin,
        calibrate_tsai_lenz,
        generate_synthetic_pairs,
        transform_error,
    )

    noises = [0.0, 0.05, 0.1, 0.5, 1.0]
    n_motions_list = [4, 8, 12, 30]
    n_trials = 50

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (label, idx) in zip(axes, [("Rotation error (deg)", 0), ("Translation error (mm)", 1)]):
        for solver, marker, name in [
            (calibrate_tsai_lenz, "o", "Tsai-Lenz"),
            (calibrate_park_martin, "s", "Park-Martin"),
        ]:
            for n in n_motions_list:
                means = []
                for noise in noises:
                    rot_errs, t_errs = [], []
                    for seed in range(n_trials):
                        R_A, t_A, R_B, t_B, R_X, t_X = generate_synthetic_pairs(
                            n_motions=n, noise_rot_deg=noise,
                            noise_trans_mm=noise * 10, seed=seed,
                        )
                        R_e, t_e = solver(R_A, t_A, R_B, t_B)
                        err = transform_error(R_e, t_e, R_X, t_X)
                        rot_errs.append(err.rotation_deg)
                        t_errs.append(err.translation_mm)
                    arr = np.array(rot_errs if idx == 0 else t_errs)
                    means.append(np.mean(arr))
                ax.plot(noises, means, marker=marker, label=f"{name} (N={n})",
                        linestyle="--" if name.startswith("Park") else "-", alpha=0.8)
        ax.set_xlabel("Per-motion sensor noise (deg)")
        ax.set_ylabel(label)
        ax.set_xscale("symlog", linthresh=0.05)
        ax.set_yscale("symlog", linthresh=0.01)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7, ncol=2, loc="lower right")
    fig.suptitle("Hand-eye calibration: error vs sensor noise, 50 trials/setting")
    fig.tight_layout()
    out = FIG_DIR / "hand_eye_error_vs_noise.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"  -> {out.relative_to(REPO)}")


# ───────────────────────────────────── PnP ─────────────────────────────────────


def plot_pnp() -> None:
    from robot_sim_vla.perception.pnp import (
        pnp_dlt,
        pnp_iterative,
        synthetic_pnp_scene,
    )

    def _err(R_e, t_e, R_gt, t_gt):
        R_err = R_gt.T @ R_e
        cos_theta = np.clip((np.trace(R_err) - 1.0) / 2.0, -1.0, 1.0)
        return float(np.degrees(np.arccos(cos_theta))), float(np.linalg.norm(t_e - t_gt) * 1000)

    noises = [0.0, 0.1, 0.3, 1.0, 3.0]
    n_points = 30
    n_trials = 50

    rot_dlt, rot_it, t_dlt, t_it = [], [], [], []
    for noise in noises:
        rdl, ril, tdl, til = [], [], [], []
        for seed in range(n_trials):
            K, X, uv, R_gt, t_gt = synthetic_pnp_scene(
                n_points=n_points, pixel_noise=noise, seed=seed
            )
            Rd, td = pnp_dlt(K, X, uv)
            Ri, ti = pnp_iterative(K, X, uv)
            r_d, t_d = _err(Rd, td, R_gt, t_gt)
            r_i, t_i = _err(Ri, ti, R_gt, t_gt)
            rdl.append(r_d); ril.append(r_i)
            tdl.append(t_d); til.append(t_i)
        rot_dlt.append(np.mean(rdl)); rot_it.append(np.mean(ril))
        t_dlt.append(np.mean(tdl)); t_it.append(np.mean(til))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(noises, rot_dlt, "o-", label="DLT (linear)")
    axes[0].plot(noises, rot_it, "s-", label="DLT + LM refinement")
    axes[0].set_xlabel("Pixel noise (px std)")
    axes[0].set_ylabel("Rotation error (deg)")
    axes[0].set_title(f"PnP rotation error (N={n_points} points)")
    axes[0].set_yscale("symlog", linthresh=0.01)
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend()

    axes[1].plot(noises, t_dlt, "o-", label="DLT (linear)")
    axes[1].plot(noises, t_it, "s-", label="DLT + LM refinement")
    axes[1].set_xlabel("Pixel noise (px std)")
    axes[1].set_ylabel("Translation error (mm)")
    axes[1].set_title("PnP translation error")
    axes[1].set_yscale("symlog", linthresh=0.1)
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend()

    fig.suptitle(f"PnP solver accuracy vs pixel noise — {n_trials} trials/setting")
    fig.tight_layout()
    out = FIG_DIR / "pnp_error_vs_noise.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"  -> {out.relative_to(REPO)}")


# ───────────────────────────────────── ICP ─────────────────────────────────────


def plot_icp() -> None:
    from robot_sim_vla.perception.icp import (
        generate_synthetic_clouds,
        icp_point_to_plane,
        icp_point_to_point,
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    # Left: convergence curves at a single setting.
    src, tgt, _, _ = generate_synthetic_clouds(n_points=3000, noise=0.001, seed=0)
    r1 = icp_point_to_point(src, tgt, max_iters=80, tol=1e-10)
    r2 = icp_point_to_plane(src, tgt, max_iters=80, tol=1e-10)
    axes[0].plot(r1.rmse_history, "o-", label=f"point-to-point ({r1.n_iters} iters)")
    axes[0].plot(r2.rmse_history, "s-", label=f"point-to-plane ({r2.n_iters} iters)")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("RMSE (m)")
    axes[0].set_yscale("log")
    axes[0].set_title("ICP convergence (1 mm noise, 100% overlap)")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend()

    # Right: final accuracy vs noise.
    noises = [0.0, 0.5e-3, 1e-3, 3e-3, 1e-2]
    rot_p2p, rot_pl = [], []
    for noise in noises:
        rps, rpls = [], []
        for seed in range(15):
            src, tgt, R_gt, t_gt = generate_synthetic_clouds(n_points=2000, noise=noise, seed=seed)
            r_a = icp_point_to_point(src, tgt, max_iters=80, tol=1e-9,
                                     max_correspondence_dist=0.1)
            r_b = icp_point_to_plane(src, tgt, max_iters=80, tol=1e-9,
                                     max_correspondence_dist=0.1)
            for r_est, store in [(r_a, rps), (r_b, rpls)]:
                R_inv = r_est.R.T
                R_err = R_gt.T @ R_inv
                cos_theta = np.clip((np.trace(R_err) - 1.0) / 2.0, -1.0, 1.0)
                store.append(np.degrees(np.arccos(cos_theta)))
        rot_p2p.append(np.mean(rps))
        rot_pl.append(np.mean(rpls))
    noises_mm = [n * 1000 for n in noises]
    axes[1].plot(noises_mm, rot_p2p, "o-", label="point-to-point")
    axes[1].plot(noises_mm, rot_pl, "s-", label="point-to-plane")
    axes[1].set_xlabel("Cloud noise (mm)")
    axes[1].set_ylabel("Rotation error (deg)")
    axes[1].set_yscale("symlog", linthresh=0.001)
    axes[1].set_title("ICP final accuracy vs cloud noise")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend()

    fig.suptitle("ICP from scratch — convergence + accuracy")
    fig.tight_layout()
    out = FIG_DIR / "icp_convergence_and_accuracy.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"  -> {out.relative_to(REPO)}")


# ───────────────────────────────────── LIBERO bar chart ─────────────────────────────────────


def plot_libero_results() -> None:
    methods = [
        ("OpenVLA-OFT\n(pretrained, language)", 100.0, "#2ecc71"),
        ("Diffusion Policy\n(100K, from scratch)", 70.0, "#3498db"),
        ("Octo-base-1.5\n(zero-shot, no LIBERO ft)", 0.0, "#95a5a6"),
    ]
    names = [m[0] for m in methods]
    scores = [m[1] for m in methods]
    colors = [m[2] for m in methods]

    fig, ax = plt.subplots(figsize=(7.5, 4))
    bars = ax.bar(names, scores, color=colors, edgecolor="black")
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(0, 110)
    ax.set_title("LIBERO-Spatial success rate (20 / 20 / 10 episodes)")
    for bar, score in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
                f"{score:.1f}%", ha="center", fontsize=11, fontweight="bold")
    ax.yaxis.grid(True, alpha=0.3)
    fig.tight_layout()
    out = FIG_DIR / "libero_spatial_methods.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"  -> {out.relative_to(REPO)}")


def main() -> None:
    print("Generating benchmark figures...")
    plot_hand_eye()
    plot_pnp()
    plot_icp()
    plot_libero_results()
    print(f"\nAll figures in {FIG_DIR.relative_to(REPO)}/")


if __name__ == "__main__":
    main()
