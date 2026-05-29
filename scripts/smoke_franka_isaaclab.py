"""Smoke test: load Franka Panda in Isaac Lab headless, step env, save a render.

Run from the `isaaclab` conda env after Isaac Sim 4.5 + Isaac Lab installed.

Usage:
    conda run -n isaaclab python scripts/smoke_franka_isaaclab.py
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num-envs", type=int, default=2)
parser.add_argument("--task", type=str, default="Isaac-Lift-Cube-Franka-v0")
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()
args.headless = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402


def main() -> None:
    out_dir = Path(__file__).parent.parent / "smoke_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "franka_isaaclab_smoke.log"
    log = open(log_path, "w")

    def say(msg: str) -> None:
        log.write(msg + "\n")
        log.flush()
        print(msg, flush=True)

    say(f"[smoke] creating env: {args.task} (num_envs={args.num_envs})")
    env_cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=args.num_envs)
    env = gym.make(args.task, cfg=env_cfg)
    say(f"[smoke] action space: {env.action_space}")
    say(f"[smoke] obs space   : {env.observation_space}")

    obs, _ = env.reset()
    say(f"[smoke] reset OK, obs type: {type(obs).__name__}")
    if isinstance(obs, dict):
        for k, v in obs.items():
            shape = tuple(v.shape) if hasattr(v, "shape") else type(v).__name__
            say(f"  obs['{k}']: {shape}")

    for t in range(20):
        action = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
        obs, reward, term, trunc, info = env.step(action)
    say(f"[smoke] stepped 20 frames OK, reward shape: {tuple(reward.shape)}, reward[0]={float(reward[0]):.4f}")

    env.close()
    say("[smoke] OK")
    log.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
