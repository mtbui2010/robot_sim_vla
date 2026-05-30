"""Evaluate Octo (rail-berkeley) on the LIBERO benchmark — JAX/Flax pipeline.

Octo's action head emits an action chunk per query. We execute it open-loop
between re-queries to match the DP/OpenVLA-OFT comparison.

Run from the `octo` conda env (after JAX 0.4.20 + octo + LIBERO installed):

    conda run -n octo python scripts/eval_octo_libero_spatial.py \
        --pretrained hf://rail-berkeley/octo-base-1.5 \
        --task-suite libero_spatial \
        --num-trials-per-task 1 \
        --unnorm-key fractal20220817_data \
        --out smoke_outputs/libero_spatial_octo
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import imageio.v3 as iio
import jax
import jax.numpy as jnp
import numpy as np

TASK_MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
NUM_STEPS_WAIT = 10
RESIZE = 256  # Octo expects ≥ 224 for primary image; resize libero 128 up to 256


def libero_frame(obs: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return (agent_256, wrist_128) numpy uint8 frames from a LIBERO observation."""
    import tensorflow as tf
    agent = tf.image.resize(obs["agentview_image"][::-1], [256, 256], "bilinear").numpy().astype(np.uint8)
    wrist = tf.image.resize(obs["robot0_eye_in_hand_image"][::-1], [128, 128], "bilinear").numpy().astype(np.uint8)
    return agent, wrist


def build_octo_obs(agent_hist: list, wrist_hist: list) -> dict:
    """Stack the last 2 frames in the history axis Octo expects."""
    assert len(agent_hist) >= 2 and len(wrist_hist) >= 2
    a = np.stack(agent_hist[-2:], axis=0)[None]   # (1, 2, 256, 256, 3)
    w = np.stack(wrist_hist[-2:], axis=0)[None]   # (1, 2, 128, 128, 3)
    return {
        "image_primary": a,
        "image_wrist": w,
        "timestep_pad_mask": np.array([[True, True]], dtype=bool),
    }


def run_episode(env, model, task_inputs, task_desc, max_steps: int, rng):
    """Re-query Octo at every step; execute only the first action of the chunk."""
    from collections import deque
    env.reset()
    init_state = task_inputs["initial_state"]
    obs = env.set_init_state(init_state)
    replay = []
    success = False

    dummy = np.zeros(7); dummy[-1] = -1.0
    action_queue: deque = deque()
    agent_hist, wrist_hist = [], []

    for t in range(max_steps + NUM_STEPS_WAIT):
        if t < NUM_STEPS_WAIT:
            obs, _, _, _ = env.step(dummy.tolist())
            continue
        replay.append(obs["agentview_image"][::-1].copy())
        a_frame, w_frame = libero_frame(obs)
        agent_hist.append(a_frame); wrist_hist.append(w_frame)
        # On the very first non-wait step, pad history by duplicating the current frame.
        if len(agent_hist) == 1:
            agent_hist.append(a_frame); wrist_hist.append(w_frame)

        if not action_queue:
            octo_obs = build_octo_obs(agent_hist, wrist_hist)
            rng, sub = jax.random.split(rng)
            actions = model.sample_actions(
                octo_obs, task_inputs["task"],
                unnormalization_statistics=task_inputs["unnorm_stat"], rng=sub,
            )
            # actions shape: (1, action_chunk_len, 7) — execute open-loop.
            for a in np.asarray(actions[0]):
                action_queue.append(a)

        a = action_queue.popleft()
        obs, _, done, _ = env.step(np.asarray(a, dtype=np.float64).tolist())
        if done:
            success = True
            break
    return success, replay


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pretrained", default="hf://rail-berkeley/octo-base-1.5")
    p.add_argument("--task-suite", default="libero_spatial")
    p.add_argument("--num-trials-per-task", type=int, default=1)
    p.add_argument("--unnorm-key", default="fractal20220817_data",
                   help="OXE dataset key for action un-normalization (zero-shot only)")
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / f"EVAL-{args.task_suite}-octo-{int(time.time())}.txt"
    log_f = open(log_path, "w")

    def say(msg: str) -> None:
        print(msg, flush=True); log_f.write(msg + "\n"); log_f.flush()

    say(f"[octo-eval] pretrained = {args.pretrained}")
    say(f"[octo-eval] suite      = {args.task_suite}")
    say(f"[octo-eval] unnorm key = {args.unnorm_key}")

    rng = jax.random.PRNGKey(args.seed)

    from octo.model.octo_model import OctoModel
    model = OctoModel.load_pretrained(args.pretrained)
    say(f"[octo-eval] loaded; JAX devices = {jax.devices()}")
    unnorm_stat = model.dataset_statistics[args.unnorm_key]["action"]

    # Monkey-patch torch.load (LIBERO uses it for init states; we're in octo env
    # which doesn't even import torch — they use numpy. But LIBERO does import torch.)
    try:
        import torch
        orig = torch.load
        def patched(*a, **k):
            k.setdefault("weights_only", False)
            return orig(*a, **k)
        torch.load = patched
    except ImportError:
        pass

    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from libero.libero.benchmark import get_benchmark
    suite = get_benchmark(args.task_suite)()
    max_steps = TASK_MAX_STEPS[args.task_suite]

    total_eps, total_succ = 0, 0
    for task_id in range(suite.n_tasks):
        task = suite.get_task(task_id)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=128, camera_widths=128)
        env.seed(0)
        init_states = suite.get_task_init_states(task_id)
        say(f"\n[task {task_id}/{suite.n_tasks-1}] {task.language}")

        # Build language task input once per task (Octo caches text encoding).
        task_text = model.create_tasks(texts=[task.language])

        for ep in range(args.num_trials_per_task):
            success, replay = run_episode(
                env, model,
                task_inputs={"initial_state": init_states[ep], "task": task_text, "unnorm_stat": unnorm_stat},
                task_desc=task.language, max_steps=max_steps, rng=rng,
            )
            total_eps += 1; total_succ += int(success)
            slug = task.language.replace(" ", "_")[:60]
            tag = "success" if success else "fail"
            mp4 = args.out / f"task{task_id:02d}_ep{ep}_{tag}_{slug}.mp4"
            if replay:
                iio.imwrite(mp4, np.stack(replay), fps=20)
            say(f"  ep {ep+1}: success={success} total={total_succ}/{total_eps} "
                f"({100*total_succ/total_eps:.1f}%)")
        env.close()

    overall = total_succ / total_eps if total_eps else 0.0
    say("\n[octo-eval] DONE")
    say(f"Total episodes: {total_eps}")
    say(f"Total successes: {total_succ}")
    say(f"Overall success rate: {overall:.4f} ({overall*100:.1f}%)")

    (args.out / "summary.json").write_text(json.dumps({
        "suite": args.task_suite, "pretrained": args.pretrained,
        "unnorm_key": args.unnorm_key, "num_trials_per_task": args.num_trials_per_task,
        "total_episodes": total_eps, "total_successes": total_succ,
        "overall_success_rate": overall,
    }, indent=2))
    log_f.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
