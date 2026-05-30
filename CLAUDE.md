# CLAUDE.md — instructions for Claude Code on this repo

This is a portfolio robotics-perception repository that benchmarks Vision-Language-Action (VLA) policies against non-VLA baselines on the LIBERO simulation benchmark, and implements classical 6D-vision foundations (hand-eye, camera-calibration, PnP, ICP) from scratch in NumPy.

It is **multi-environment by design**: the heavy frameworks (Isaac Sim, OpenVLA-OFT, LeRobot, Octo) have incompatible Python pins, so this repo uses **four isolated conda environments** instead of one. Always pick the right env for the task.

## 1. Where to do what

| If the user asks about… | …work in this conda env | Entry point |
|---|---|---|
| LIBERO eval with pretrained OpenVLA-OFT | `openvla-oft` | `make eval-libero-{spatial,object,goal,10,all}` |
| Training a Diffusion Policy on LIBERO | `lerobot` | `make train-dp-libero SUITE=…` (after `make convert-libero-to-lerobot`) |
| Evaluating a trained DP on LIBERO | `lerobot` | `make eval-dp-libero` |
| Evaluating Octo on LIBERO (zero-shot) | `octo` | `python scripts/eval_octo_libero_spatial.py …` |
| Franka load/smoke in MuJoCo | `openvla-oft` | `make smoke-mujoco` |
| Franka load/smoke in Isaac Lab | `isaaclab` | `make smoke-isaaclab` |
| Classical CV modules (hand-eye, calib, PnP, ICP) | any env w/ NumPy + SciPy; tests run from `openvla-oft` | `pytest tests/` |
| Regenerate benchmark plots | `openvla-oft` | `python scripts/plot_benchmarks.py` |

`make help` lists every Makefile target in a coloured table; `make check` verifies all three "main" envs (lerobot, openvla-oft, isaaclab) are healthy.

## 2. Project layout

```
robot_sim_vla/
├── Makefile                  # 25+ targets; SoT for every workflow
├── README.md                 # portfolio-facing project doc, plots embedded
├── CLAUDE.md                 # this file
├── pyproject.toml            # editable `robot_sim_vla` package
├── .claude/
│   ├── settings.json         # committed, team-wide allowlist
│   └── settings.local.json   # user-specific (gitignored)
├── docs/
│   └── figures/              # benchmark PNGs embedded in README
├── envs/                     # pip freeze for openvla-oft / lerobot / isaaclab
├── scripts/
│   ├── smoke_franka_*.py
│   ├── eval_*.py             # OpenVLA-OFT (shell wrapper), DP, Octo
│   ├── benchmark_*.py        # hand-eye / pnp / icp parameter sweeps
│   ├── plot_benchmarks.py    # regenerates docs/figures/*.png
│   └── help_*.txt            # training-help bodies; rendered via envsubst
├── src/robot_sim_vla/
│   ├── perception/           # classical-CV foundations (from scratch)
│   │   ├── hand_eye.py       # Tsai-Lenz + Park-Martin
│   │   ├── camera_calibration.py  # Zhang 2000 (linear)
│   │   ├── pnp.py            # DLT + Levenberg-Marquardt
│   │   └── icp.py            # point-to-point + point-to-plane
│   ├── datasets/
│   │   └── libero_to_lerobot.py   # HDF5 → LeRobotDataset converter
│   ├── policies/
│   │   └── baselines.py      # stub for DP / Octo / SmolVLA baselines
│   ├── tasks/, utils/        # placeholder modules
├── tests/                    # 28 pytest cases, all green
└── smoke_outputs/            # sample eval logs + sample_*.mp4 rollouts
```

External repos this project consumes (cloned into `/home/trung/trung_workdir/remote_dir/`, not this repo):
- `openvla-oft/` — Stanford OpenVLA fine-tuning repo; `experiments/robot/libero/run_libero_eval.py` is the upstream OpenVLA eval that we wrap from the Makefile.
- `LIBERO/` — Lifelong-Robot-Learning LIBERO repo; ships the BDDL files, init states, and demos.
- `IsaacLab/` — NVIDIA Isaac Lab v2.0.2.
- `lerobot/` — HuggingFace LeRobot 0.3.4.
- `octo/` — rail-berkeley Octo (NOT the `octo` PyPI package, which is unrelated).

## 3. Key gotchas (these have already cost time once)

- **Isaac Sim swallows stdout.** Scripts run from the `isaaclab` env must log progress to a file under `smoke_outputs/` in addition to printing. See `scripts/smoke_franka_isaaclab.py` for the pattern.
- **`OMNI_KIT_ACCEPT_EULA=YES`** is required before `import isaacsim`. The `isaaclab` env's conda activate script sets it automatically; outside the env, set it manually.
- **`torch.load` in LIBERO** uses the old `weights_only=False` default. PyTorch ≥ 2.6 changed the default — monkey-patch `torch.load` before calling LIBERO's init-state loader (see `scripts/eval_dp_libero_spatial.py`).
- **PyPI `octo` is NOT rail-berkeley Octo.** It's an unrelated plugin framework. Install Octo from source: `pip install -e remote_dir/octo` after pinning `jax==0.4.20`, `jaxlib==0.4.20+cuda12.cudnn89`, `scipy<1.13`, `numpy==1.24.3`.
- **LIBERO HDF5 `robot_states` is NOT joint positions.** It's `[gripper_qpos(2), eef_pos(3), eef_quat(4)] = 9D`. Same schema is what the trained DP and DP eval consume.
- **LIBERO HDF5 RGB needs only a single vertical flip** (`img[::-1]`) to be in natural orientation. OpenVLA-OFT's RLDS preprocessing also applies a horizontal flip; do not copy that step unless you're using RLDS.
- **`make train-dp-libero` errors if the output dir exists.** Run `make clean-dp-output` first or pass `--resume` in the underlying lerobot train CLI.
- **Heredocs in Makefile recipes break across line boundaries.** Use `envsubst < scripts/help_*.txt` for multi-line help bodies instead of embedded heredocs.

## 4. Conventions

- Code is pure NumPy where possible — the perception modules deliberately avoid OpenCV in the math (cv2 is only used in optional comparison tests). This is a portfolio choice: the math is derived inline so a reviewer can read it.
- Every classical-CV module ships with a `synthetic_*_scene()` generator next to it, so tests don't need any external assets.
- Tests under `tests/` run in the `openvla-oft` env (it has cv2 + pytest + numpy 1.26 which is compatible with everything we need). `tests/test_envs.py` spawns subprocesses into the other two envs to check their health.
- New Makefile targets that produce artefacts (renders, checkpoints, datasets) should write under `smoke_outputs/`, `runs/`, or `~/lerobot_data/` and add the right pattern to `.gitignore`.
- Commit messages are detailed (multi-line bodies). Prefer a single commit per phase milestone.

## 5. Reproducible status as of last commit

- 11 commits on `main`
- 28 / 28 pytest cases pass
- Disk: ~3 GB project + ~32 GB DP checkpoints + ~14 GB OpenVLA cached + 176 MB converted LeRobotDataset
- Hardware tested on: 4× NVIDIA RTX A6000 48 GB, Ubuntu 22.04, CUDA driver 570
- Key benchmark numbers (LIBERO-Spatial, 20 ep): OpenVLA-OFT 100.0% • LeRobot DP 70.0% • Octo zero-shot 0.0%

## 6. Common follow-ups

- **Add Octo fine-tune on libero_spatial:** write a custom `libero_spatial_dataset_transform` for Octo's `oxe_standardization_transforms.py`, point `scripts/configs/finetune_config.py` at `modified_libero_rlds`, run `scripts/finetune.py`. ~4-6 h training on 1× A6000.
- **Extend the DP comparison to other LIBERO suites:** `make convert-libero-to-lerobot SUITE=libero_object && make train-dp-libero SUITE=libero_object`. Each suite is ~6 h end-to-end.
- **Add a multi-view 3D reconstruction module:** triangulation belongs alongside PnP. Pattern would mirror `perception/pnp.py`.
- **Hybrid VLA + classical IBVS:** the perception modules already give you the geometry; what's missing is a closed-loop controller that mixes OpenVLA action chunks with PnP-driven corrections.
- **Sim-to-real:** the user has an xArm + xArm SDK in `remote_dir/xarm_ros2/`. Phase 5 would wire the converted-dataset pipeline to xArm and measure the gap.

## 7. Style / preferences

- The user (Trung) communicates in Vietnamese; reply in Vietnamese when they do.
- Code and code comments stay in English (recruiter-facing portfolio).
- Prefer terse status updates between tool calls (e.g., "Running … (~5 min)") over long explanations during multi-step work.
- For long-running training/eval, kick off in background with `run_in_background` and don't poll; the system notifies on completion.
- Plot files (`docs/figures/*.png`) are committed deliberately as documentation; everything else under `docs/`, `runs/`, `smoke_outputs/` (except `EVAL-*.txt`, `summary.json`, `sample_*.mp4`) is gitignored.
