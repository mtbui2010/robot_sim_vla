"""Smoke test: load Franka Panda in MuJoCo via robosuite, step the env, save a render."""
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import robosuite as suite

OUT_DIR = Path(__file__).parent.parent / "smoke_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

env = suite.make(
    env_name="Lift",
    robots="Panda",
    has_renderer=False,
    has_offscreen_renderer=True,
    use_camera_obs=True,
    camera_names=["frontview", "agentview"],
    camera_heights=480,
    camera_widths=640,
    control_freq=20,
    horizon=50,
)

obs = env.reset()
print(f"obs keys: {list(obs.keys())[:8]}{'...' if len(obs) > 8 else ''}")
print(f"action space: {env.action_dim}")

frames_front, frames_agent = [], []
for t in range(20):
    action = np.zeros(env.action_dim)
    obs, _, _, _ = env.step(action)
    frames_front.append(obs["frontview_image"][::-1])
    frames_agent.append(obs["agentview_image"][::-1])

iio.imwrite(OUT_DIR / "franka_mujoco_frontview.png", frames_front[-1])
iio.imwrite(OUT_DIR / "franka_mujoco_agentview.png", frames_agent[-1])
iio.imwrite(OUT_DIR / "franka_mujoco_frontview.mp4", np.stack(frames_front), fps=20)

print(f"Saved renders to {OUT_DIR}/")
env.close()
print("OK")
