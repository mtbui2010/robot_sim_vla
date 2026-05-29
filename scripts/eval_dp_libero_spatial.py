"""Evaluate a trained LeRobot Diffusion Policy on the LIBERO-Spatial benchmark.

This is the bridge that lets us compare a non-VLA policy (DP) head-to-head
with the OpenVLA-OFT eval we already have. We can't reuse `lerobot-eval`
because LeRobot's built-in eval only supports aloha/pusht/xarm — not LIBERO.

Approach:
1. Load DP checkpoint via lerobot's `PreTrainedPolicy.from_pretrained`.
2. For each LIBERO task (10 tasks in libero_spatial), spin up the LIBERO env
   using LIBERO's own `get_libero_path`, `get_benchmark`, `Libero_Tabletop_Manipulation`
   wrapper — same pattern as openvla-oft's run_libero_eval.py.
3. For each initial state, run a rollout:
     - Get obs (agentview + eye_in_hand RGB, robot proprio state)
     - Build the LeRobot-style observation dict (CHW float32 tensor + normalized state)
     - Call `policy.select_action(obs)` to get the 7D action chunk
     - Step the env open-loop for the chunk length, then re-query
4. Track success rate per task, write EVAL log mirroring openvla-oft's format
   so the existing README table comparison is direct.

Usage:
    conda run -n openvla-oft python scripts/eval_dp_libero_spatial.py \
        --checkpoint /home/trung/trung_workdir/robot_sim_vla/runs/lerobot_dp_libero_spatial/checkpoints/last/pretrained_model \
        --num-trials-per-task 2 \
        --out smoke_outputs/libero_spatial_dp/

Why openvla-oft env (not lerobot env)?
- LIBERO is installed in openvla-oft env.
- lerobot is also installable in openvla-oft (or vice-versa) but easier path:
  install lerobot into openvla-oft env's python env so this script can do both.
- Alternative: install LIBERO + robosuite into lerobot env (heavier).

STATUS: stub — finish after the 100K-step DP training completes.
TODO:
- pip install lerobot into openvla-oft env (or vice-versa)
- Implement the rollout loop, mirroring experiments/robot/libero/run_libero_eval.py
- Save per-episode rollout MP4s in `--out` to match the OpenVLA-OFT layout
"""
from __future__ import annotations

import argparse
import pathlib
import sys


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=pathlib.Path, required=True)
    p.add_argument("--task-suite-name", default="libero_spatial")
    p.add_argument("--num-trials-per-task", type=int, default=2)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()

    print("This script is a stub. See module docstring for the implementation plan.")
    print(f"Checkpoint:           {args.checkpoint}")
    print(f"Task suite:           {args.task_suite_name}")
    print(f"Num trials per task:  {args.num_trials_per_task}")
    print(f"Output dir:           {args.out}")
    print()
    print("Next steps to wire this up after DP training finishes:")
    print(" 1. pip install lerobot into the openvla-oft env (or do the inverse split)")
    print(" 2. Port the rollout loop from "
          "$REMOTE_DIR/openvla-oft/experiments/robot/libero/run_libero_eval.py")
    print(" 3. Replace the OpenVLA prediction call with "
          "    `policy.select_action(observation_dict)` from lerobot.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
