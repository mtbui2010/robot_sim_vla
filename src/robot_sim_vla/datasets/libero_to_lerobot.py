"""Convert LIBERO HDF5 demonstrations to LeRobotDataset format.

LIBERO ships each task suite (libero_spatial, libero_object, libero_goal, libero_10)
as 10 HDF5 files, one per task, with 50 demos per file (~500 demos per suite).

Per demo, the HDF5 file stores:
- actions:                     (T, 7)  float64  — delta EE pose (6) + gripper
- obs/agentview_rgb:           (T, 128, 128, 3) uint8 — 3rd-person camera
- obs/eye_in_hand_rgb:         (T, 128, 128, 3) uint8 — wrist camera
- obs/ee_pos, obs/ee_ori, obs/ee_states, robot_states (T, 9)
- rewards, dones

Language instruction is in data.attrs['problem_info'] (JSON, key 'language_instruction').

LeRobotDataset features we emit:
- observation.images.agentview: video (128, 128, 3)
- observation.images.wrist:     video (128, 128, 3)
- observation.state:            float32 (9,) — robot_states
- action:                       float32 (7,)
- task index from the natural language instruction (one per task file)

Usage:
    python -m robot_sim_vla.datasets.libero_to_lerobot \
        --src /home/trung/trung_workdir/remote_dir/LIBERO/libero/datasets/libero_spatial \
        --repo-id libero_local/libero_spatial \
        --root /home/trung/lerobot_data/libero_spatial

Run from the `lerobot` conda env (needs h5py + lerobot installed).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys
import time

import h5py
import numpy as np

# `lerobot` only needs to be importable when running the converter; importing
# this module from other envs (openvla-oft for tests, etc.) should not require
# the lerobot install. Defer the heavy import until convert_suite() is called.

LIBERO_FPS = 20  # libero uses robosuite control_freq=20
IMG_HW = 128
STATE_DIM = 9     # LIBERO robot_states
ACTION_DIM = 7    # delta EE 6 + gripper 1


def _features() -> dict:
    return {
        "observation.images.agentview": {
            "dtype": "video",
            "shape": (IMG_HW, IMG_HW, 3),
            "names": ["height", "width", "channel"],
        },
        "observation.images.wrist": {
            "dtype": "video",
            "shape": (IMG_HW, IMG_HW, 3),
            "names": ["height", "width", "channel"],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (STATE_DIM,),
            "names": [f"s{i}" for i in range(STATE_DIM)],
        },
        "action": {
            "dtype": "float32",
            "shape": (ACTION_DIM,),
            "names": ["dx", "dy", "dz", "drx", "dry", "drz", "gripper"],
        },
    }


def _flip_to_natural(img: np.ndarray) -> np.ndarray:
    """LIBERO RGB is captured with OpenGL convention (y-flipped). Flip to natural."""
    return img[::-1].copy()


def _iter_hdf5_demos(hdf5_path: pathlib.Path):
    with h5py.File(hdf5_path, "r") as f:
        problem_info = json.loads(f["data"].attrs["problem_info"])
        language_instruction = problem_info["language_instruction"]

        demo_keys = sorted(f["data"].keys(), key=lambda k: int(k.split("_")[1]))
        for demo_key in demo_keys:
            demo = f[f"data/{demo_key}"]
            yield {
                "task": language_instruction,
                "actions": demo["actions"][:].astype(np.float32),
                "states": demo["robot_states"][:].astype(np.float32),
                "agentview": demo["obs/agentview_rgb"][:],
                "wrist": demo["obs/eye_in_hand_rgb"][:],
            }


def convert_suite(
    src_dir: pathlib.Path,
    repo_id: str,
    root: pathlib.Path | None,
    overwrite: bool = False,
    max_demos_per_file: int | None = None,
):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    hdf5_files = sorted(src_dir.glob("*.hdf5"))
    if not hdf5_files:
        raise FileNotFoundError(f"No HDF5 files in {src_dir}")
    print(f"Found {len(hdf5_files)} HDF5 files in {src_dir.name}", flush=True)

    if root is not None and root.exists() and overwrite:
        print(f"Overwrite: removing existing {root}", flush=True)
        shutil.rmtree(root)

    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        robot_type="franka_panda",
        fps=LIBERO_FPS,
        features=_features(),
        root=root,
        use_videos=True,
        image_writer_threads=8,
        image_writer_processes=0,
    )

    total_frames = 0
    total_episodes = 0
    t_start = time.time()

    for file_idx, hdf5_path in enumerate(hdf5_files):
        n_demos_in_file = 0
        for demo in _iter_hdf5_demos(hdf5_path):
            if max_demos_per_file is not None and n_demos_in_file >= max_demos_per_file:
                break
            n_demos_in_file += 1

            T = demo["actions"].shape[0]
            assert demo["states"].shape == (T, STATE_DIM)
            assert demo["agentview"].shape == (T, IMG_HW, IMG_HW, 3)
            assert demo["wrist"].shape == (T, IMG_HW, IMG_HW, 3)

            for t in range(T):
                frame = {
                    "observation.images.agentview": _flip_to_natural(demo["agentview"][t]),
                    "observation.images.wrist": _flip_to_natural(demo["wrist"][t]),
                    "observation.state": demo["states"][t],
                    "action": demo["actions"][t],
                }
                dataset.add_frame(frame, task=demo["task"])

            dataset.save_episode()
            total_episodes += 1
            total_frames += T

        elapsed = time.time() - t_start
        rate = total_frames / max(elapsed, 1e-6)
        print(
            f"  [{file_idx+1}/{len(hdf5_files)}] {hdf5_path.name}: +{n_demos_in_file} demos | "
            f"total {total_episodes} eps, {total_frames} frames | {rate:.0f} fps | {elapsed:.0f}s",
            flush=True,
        )

    print(
        f"Done. {total_episodes} episodes, {total_frames} frames in {time.time() - t_start:.0f}s.",
        flush=True,
    )
    return dataset


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=pathlib.Path, required=True, help="LIBERO HDF5 suite folder")
    p.add_argument("--repo-id", required=True, help="LeRobotDataset repo id (e.g. libero_local/libero_spatial)")
    p.add_argument("--root", type=pathlib.Path, default=None, help="Output root (defaults to $LEROBOT_HOME)")
    p.add_argument("--overwrite", action="store_true", help="Delete --root before converting")
    p.add_argument("--max-demos-per-file", type=int, default=None,
                   help="Cap demos per HDF5 file (for smoke tests)")
    args = p.parse_args()

    convert_suite(
        src_dir=args.src,
        repo_id=args.repo_id,
        root=args.root,
        overwrite=args.overwrite,
        max_demos_per_file=args.max_demos_per_file,
    )


if __name__ == "__main__":
    sys.exit(main())
