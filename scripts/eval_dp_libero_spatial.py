"""Evaluate a trained LeRobot Diffusion Policy on the LIBERO benchmark.

Mirrors the structure of openvla-oft's experiments/robot/libero/run_libero_eval.py
but swaps the OpenVLA prediction call for `policy.select_action(obs)` from LeRobot.

Run from the `lerobot` conda env (after `pip install -e LIBERO` + robosuite + bddl):

    conda run -n lerobot python scripts/eval_dp_libero_spatial.py \
        --checkpoint /home/trung/trung_workdir/robot_sim_vla/runs/lerobot_dp_libero_spatial/checkpoints/last/pretrained_model \
        --task-suite libero_spatial \
        --num-trials-per-task 2 \
        --out smoke_outputs/libero_spatial_dp

State mapping note:
    The DP was trained on LIBERO HDF5 `robot_states` (9 = 7 joint pos + 2 gripper qpos).
    At eval time we reconstruct that from robosuite obs:
        np.concatenate([obs["robot0_joint_pos"], obs["robot0_gripper_qpos"]])

Image mapping note:
    LIBERO HDF5 frames are OpenGL-convention (y-flipped); our converter flipped
    them once to natural orientation before encoding to AV1 video. The live
    robosuite renderer also returns y-flipped frames, so we apply the SAME flip
    here (and a 180-degree rotation to match openvla-oft's `get_libero_image`,
    which does img[::-1, ::-1] — vertical + horizontal flip).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
from collections import deque

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import imageio.v3 as iio
import numpy as np
import torch

# LIBERO's get_task_init_states uses torch.load without weights_only=False,
# but the .pt files store numpy reconstruction artifacts. PyTorch >= 2.6 made
# weights_only=True the default, which rejects those globals. Monkey-patch the
# load call to fall back to weights_only=False — trusted data, not user input.
_orig_torch_load = torch.load
def _legacy_torch_load(*args, **kwargs):  # noqa: D401
    kwargs.setdefault("weights_only", False)
    return _orig_torch_load(*args, **kwargs)
torch.load = _legacy_torch_load

# Match openvla-oft's max-steps-per-suite so the comparison is apples-to-apples.
TASK_MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}
NUM_STEPS_WAIT = 10            # let the scene settle
LIBERO_RES = 128                # robosuite render res (matches training)


def get_libero_env(task, resolution: int = LIBERO_RES):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(
        bddl_file_name=bddl,
        camera_heights=resolution,
        camera_widths=resolution,
    )
    env.seed(0)
    return env, task.language


def libero_obs_to_lerobot(obs: dict, device: torch.device) -> dict:
    """Build a single-frame observation dict in the schema LeRobot DP expects."""
    # 180-degree rotation to match what the converter wrote.
    agentview = obs["agentview_image"][::-1].copy()
    wrist = obs["robot0_eye_in_hand_image"][::-1].copy()
    # HWC uint8 -> CHW float32 in [0, 1]
    agentview_t = torch.from_numpy(agentview).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(device)
    wrist_t = torch.from_numpy(wrist).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(device)
    # LIBERO HDF5 `robot_states` is [gripper_qpos(2), eef_pos(3), eef_quat(4)] = 9D
    state = np.concatenate([
        obs["robot0_gripper_qpos"],
        obs["robot0_eef_pos"],
        obs["robot0_eef_quat"],
    ]).astype(np.float32)
    state_t = torch.from_numpy(state).unsqueeze(0).to(device)
    return {
        "observation.images.agentview": agentview_t,
        "observation.images.wrist": wrist_t,
        "observation.state": state_t,
    }


def run_episode(env, policy, task_description, max_steps: int, device: torch.device, initial_state):
    policy.reset()
    replay = []
    success = False
    env.reset()
    obs = env.set_init_state(initial_state)
    t = 0
    dummy = np.zeros(7); dummy[-1] = -1   # gripper open, no motion
    while t < max_steps + NUM_STEPS_WAIT:
        if t < NUM_STEPS_WAIT:
            obs, _, _, _ = env.step(dummy.tolist())
            t += 1
            continue
        # log a flipped natural-orientation frame
        replay.append(obs["agentview_image"][::-1].copy())
        lerobot_obs = libero_obs_to_lerobot(obs, device)
        with torch.inference_mode():
            action_t = policy.select_action(lerobot_obs)
        action = action_t.squeeze(0).cpu().numpy().astype(np.float64)
        obs, _, done, _ = env.step(action.tolist())
        if done:
            success = True
            break
        t += 1
    return success, replay


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=pathlib.Path, required=True)
    p.add_argument("--task-suite", default="libero_spatial")
    p.add_argument("--num-trials-per-task", type=int, default=2)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / f"EVAL-{args.task_suite}-dp-{int(time.time())}.txt"
    log_f = open(log_path, "w")

    def say(msg: str) -> None:
        print(msg, flush=True)
        log_f.write(msg + "\n"); log_f.flush()

    say(f"[dp-eval] checkpoint = {args.checkpoint}")
    say(f"[dp-eval] suite      = {args.task_suite}")
    say(f"[dp-eval] trials/task= {args.num_trials_per_task}")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(args.device)
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    policy = DiffusionPolicy.from_pretrained(str(args.checkpoint))
    policy.to(device); policy.eval()
    say(f"[dp-eval] policy loaded: {type(policy).__name__}, n_params="
        f"{sum(p.numel() for p in policy.parameters()):,}")

    from libero.libero.benchmark import get_benchmark
    suite = get_benchmark(args.task_suite)()
    max_steps = TASK_MAX_STEPS[args.task_suite]

    total_eps, total_succ = 0, 0
    for task_id in range(suite.n_tasks):
        task = suite.get_task(task_id)
        env, task_desc = get_libero_env(task)
        init_states = suite.get_task_init_states(task_id)
        say(f"\n[task {task_id}/{suite.n_tasks - 1}] {task_desc}")

        task_eps, task_succ = 0, 0
        for ep in range(args.num_trials_per_task):
            success, replay = run_episode(env, policy, task_desc, max_steps, device, init_states[ep])
            task_eps += 1; total_eps += 1
            if success:
                task_succ += 1; total_succ += 1

            # save mp4 of the rollout
            tag = "success" if success else "fail"
            slug = task_desc.replace(" ", "_")[:60]
            mp4 = args.out / f"task{task_id:02d}_ep{ep}_{tag}_{slug}.mp4"
            if replay:
                iio.imwrite(mp4, np.stack(replay), fps=20)
            say(f"  ep {ep + 1}: success={success}  total={total_succ}/{total_eps} "
                f"({100.0 * total_succ / total_eps:.1f}%)")
        env.close()
        say(f"  task success rate: {task_succ}/{task_eps} = {100.0 * task_succ / task_eps:.1f}%")

    overall = total_succ / total_eps if total_eps else 0.0
    say("\n[dp-eval] DONE")
    say(f"Total episodes: {total_eps}")
    say(f"Total successes: {total_succ}")
    say(f"Overall success rate: {overall:.4f} ({overall * 100:.1f}%)")

    summary = {
        "suite": args.task_suite,
        "checkpoint": str(args.checkpoint),
        "num_trials_per_task": args.num_trials_per_task,
        "total_episodes": total_eps,
        "total_successes": total_succ,
        "overall_success_rate": overall,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    log_f.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
