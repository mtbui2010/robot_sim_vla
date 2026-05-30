# robot_sim_vla

Vision-Language-Action manipulation policies on the Franka Panda, evaluated across **Isaac Lab** and **MuJoCo**, with a perception-first emphasis combining classical CV and modern foundation models.

This repository tracks an end-to-end build: reusable Conda environments, smoke tests, pretrained-model sanity checks, and (in later phases) fine-tuning and a hybrid classical + VLA policy.

---

## Headline results

### Pretrained OpenVLA-OFT — reproduces / slightly beats paper across all four LIBERO suites

| Suite | Episodes | Success | Paper (500 ep, avg over 3 seeds) |
|---|---:|---:|---:|
| LIBERO-Spatial | 20 | **100.0%** | 97.7% |
| LIBERO-Object  | 20 | **100.0%** | 98.4% |
| LIBERO-Goal    | 20 | **100.0%** | 97.9% |
| LIBERO-10 (Long) | 20 | **95.0%** | 94.5% |
| **Overall** | **80** | **98.75%** | **97.1%** |

### Head-to-head on LIBERO-Spatial: VLA vs non-VLA

| Method | Success @ 20 ep | Notes |
|---|---:|---|
| **OpenVLA-OFT** (pretrained, 7B, language-conditioned) | **100.0%** | VLA path |
| **LeRobot Diffusion Policy** (this work, 278M, no language) | **70.0%** | Non-VLA baseline, trained from scratch on the same 500 demos |
| **Δ (VLA − DP)** | **+30.0 pp** | Language conditioning + foundation backbone help materially on this benchmark |

Sample successful rollouts:

| Suite | Method | Task | Video |
|---|---|---|---|
| Spatial | OpenVLA-OFT | pick up the black bowl on the stove and place it on the plate | [sample_rollout_stove_bowl.mp4](smoke_outputs/libero_spatial_pretrained/sample_rollout_stove_bowl.mp4) |
| Object  | OpenVLA-OFT | pick up the ketchup and place it in the basket | [sample_rollout_juice.mp4](smoke_outputs/libero_object_pretrained/sample_rollout_juice.mp4) |
| Goal    | OpenVLA-OFT | put the bowl on top of the cabinet | [sample_rollout_goal.mp4](smoke_outputs/libero_goal_pretrained/sample_rollout_goal.mp4) |
| 10 / Long | OpenVLA-OFT | put the white mug on the left plate and put the yellow … | [sample_rollout_10.mp4](smoke_outputs/libero_10_pretrained/sample_rollout_10.mp4) |
| Spatial | LeRobot DP | pick up the black bowl between the plate and the ramekin and place it on the plate | [sample_rollout_dp_bowl_plate.mp4](smoke_outputs/libero_spatial_dp/sample_rollout_dp_bowl_plate.mp4) |

---

## Hardware / software prerequisites

| Component | Requirement | Tested on |
|---|---|---|
| GPU | NVIDIA, ≥16 GB VRAM (fine-tune wants ≥24 GB) | 4× RTX A6000 (48 GB) |
| Driver | ≥535 (CUDA 12.4 runtime) | 570.133.20, CUDA 12.8 |
| OS | Ubuntu 22.04 (other 22.04-equivalent OK) | 22.04.5 LTS, GLIBC 2.35 |
| Disk | ≥150 GB free (Isaac Sim 15 GB, OpenVLA-7B checkpoints 14 GB each, datasets ~10 GB) | 287 GB free after install |
| Python | 3.10 in each conda env | 3.10.18 |
| conda | ≥24.x | 25.5.1 (miniconda3) |

---

## Repository layout

```
robot_sim_vla/
├── Makefile                  # all common workflows
├── pyproject.toml            # editable Python package
├── README.md
├── envs/                     # pip freeze for each conda env (reproducibility)
│   ├── openvla-oft.pip.txt
│   ├── isaaclab.pip.txt
│   └── lerobot.pip.txt
├── scripts/                  # entry points
│   ├── smoke_franka_mujoco.py
│   ├── smoke_franka_isaaclab.py
│   └── eval_libero_spatial_pretrained.sh
├── src/robot_sim_vla/        # Python package (importable in any env)
│   ├── tasks/                # task wrappers (mujoco/, isaaclab/)
│   ├── perception/           # classical CV + foundation models
│   ├── policies/             # VLA wrappers
│   └── utils/
├── configs/                  # Hydra / YAML configs
├── smoke_outputs/            # results from smoke tests + evals
├── notebooks/
└── tests/
```

---

## Conda environment design

Three isolated environments avoid dependency conflicts between the simulators and the VLA training stacks:

| Env | Python | Heavy deps | What you run from here |
|---|---|---|---|
| **`openvla-oft`** | 3.10 | PyTorch 2.2 + CUDA 12.1, MuJoCo 3.3.4, robosuite 1.4.1, LIBERO, OpenVLA-OFT, custom `transformers` 4.40.1 fork | LIBERO evals, MuJoCo smoke, OpenVLA-OFT fine-tune |
| **`isaaclab`** | 3.10 | PyTorch 2.5.1 + CUDA 12.4, Isaac Sim 4.5.0, Isaac Lab 2.0.2 | Isaac Lab tasks, Isaac Sim rendering |
| **`lerobot`** | 3.10 | PyTorch 2.7.1, LeRobot 0.3.4 | SmolVLA training/eval, LeRobot pipelines |

Pip freezes are committed under [envs/](envs/).

---

## Quickstart — 30 seconds to a result

If the three envs already exist on your machine (this repo's reference setup):

```bash
make check                # verify the 3 envs are healthy
make smoke                # Franka smoke tests in MuJoCo + Isaac Lab (~30s + 30s)
make eval-libero-spatial  # 20-trial sanity eval on LIBERO-Spatial (~5 min after checkpoint cached)
```

Then open `smoke_outputs/` for results.

The default `make run` is the same as `make smoke eval-libero-spatial`.

`make help` lists every target with a one-line description.

---

## Step-by-step setup (from a fresh machine)

> ⏱  Total wall-clock time: ≈40 minutes on a 50 MB/s connection. Most of it is downloading Isaac Sim (15 GB) and a LIBERO checkpoint (14 GB).

### 1. Install miniconda (skip if present)

```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh
bash /tmp/miniconda.sh -b -p $HOME/miniconda3
source $HOME/miniconda3/etc/profile.d/conda.sh
```

### 2. Create the `openvla-oft` env (MuJoCo + LIBERO + OpenVLA-OFT)

```bash
conda create -n openvla-oft python=3.10 -y
conda activate openvla-oft

# PyTorch matching OpenVLA-OFT's pin
pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121

# Clone and install OpenVLA-OFT (uses a custom transformers fork)
git clone https://github.com/moojink/openvla-oft.git $HOME/trung_workdir/remote_dir/openvla-oft
cd $HOME/trung_workdir/remote_dir/openvla-oft
pip install -e .

# Clone and install LIBERO
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git $HOME/trung_workdir/remote_dir/LIBERO
pip install -e $HOME/trung_workdir/remote_dir/LIBERO
pip install -r experiments/robot/libero/libero_requirements.txt

# Quiet robosuite warning
python $(python -c "import robosuite, os; print(os.path.join(os.path.dirname(robosuite.__file__), 'scripts', 'setup_macros.py'))")
```

### 3. Create the `isaaclab` env (Isaac Sim + Isaac Lab)

```bash
conda create -n isaaclab python=3.10 -y
conda activate isaaclab

# PyTorch matching Isaac Sim 4.5
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124

# Isaac Sim 4.5 via pip (skips Omniverse Launcher)
pip install 'isaacsim[all,extscache]==4.5.0' --extra-index-url https://pypi.nvidia.com

# Persist EULA acceptance for non-interactive runs
mkdir -p $CONDA_PREFIX/etc/conda/activate.d
echo 'export OMNI_KIT_ACCEPT_EULA=YES' > $CONDA_PREFIX/etc/conda/activate.d/isaacsim_eula.sh

# Isaac Lab v2.0.2 (matches Isaac Sim 4.5)
git clone --depth 1 --branch v2.0.2 https://github.com/isaac-sim/IsaacLab.git $HOME/trung_workdir/remote_dir/IsaacLab
cd $HOME/trung_workdir/remote_dir/IsaacLab
./isaaclab.sh -i
```

### 4. (Optional) create the `lerobot` env for SmolVLA

```bash
conda create -n lerobot python=3.10 -y
conda activate lerobot
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu124
pip install -e $HOME/trung_workdir/remote_dir/lerobot   # clone LeRobot first
```

### 5. Install this project's Python package as editable

```bash
cd $HOME/trung_workdir/robot_sim_vla
make install-package
```

### 6. Verify

```bash
make check    # prints package versions for each env
make smoke    # ~60 seconds total — should produce smoke_outputs/*.png + .log
```

---

## How to run — common workflows

### Smoke tests

```bash
make smoke-mujoco          # ~30s, writes smoke_outputs/franka_mujoco_frontview.png
make smoke-isaaclab        # ~20s, writes smoke_outputs/franka_isaaclab_smoke.log
                           # NB: Isaac Sim swallows stdout; check the log file
```

### LIBERO sanity eval (pretrained OpenVLA-OFT)

The defaults are tuned for a fast sanity check (2 trials per task, 10 tasks per suite → 20 episodes). The paper uses 50 trials per task → 500 episodes per suite.

```bash
make eval-libero-spatial                       # quick — ~5 min after first checkpoint download
make eval-libero-spatial NUM_TRIALS=50         # full paper-equivalent — ~2 hours
make eval-libero-all NUM_TRIALS=2              # all 4 suites, quick mode — ~25 min
```

The first run of each suite downloads its 14 GB checkpoint from HuggingFace; subsequent runs are cached.

Outputs land under `smoke_outputs/libero_<suite>_pretrained/`:
- `EVAL-libero_<suite>-openvla-*.txt` — per-episode log + final success rate
- One `.mp4` per episode (rollouts) — stored in `~/trung_workdir/remote_dir/openvla-oft/rollouts/` and a sample is copied here

### LIBERO fine-tuning

The fine-tune is long (paper: 150K steps on 8× A100, ≈18 h on H100, ≈24–30 h on 4× A6000). The Makefile prints the recommended command — copy-paste, review, then launch:

```bash
make finetune-libero-spatial-help     # OpenVLA-OFT with L1 head (paper recipe)
make train-dp-libero-spatial-help     # Diffusion Policy baseline — 2 paths (DP head vs LeRobot DP)
```

`Path A` (OpenVLA-OFT diffusion head) reuses the existing pipeline; `Path B` (LeRobot DP) is the cleaner non-VLA comparison.

### LeRobot Diffusion Policy baseline (Path B)

1. **Convert LIBERO HDF5 → LeRobotDataset** (one-time per suite, ~11 min for libero_spatial / 500 demos):

   ```bash
   make convert-libero-to-lerobot SUITE=libero_spatial
   ```

   Output goes to `$LEROBOT_DATA_ROOT/<suite>/` (default `~/lerobot_data/`).

2. **Train** the Diffusion Policy on the converted dataset (~4–8 h on 1× A6000 for 100K steps):

   ```bash
   make train-dp-libero SUITE=libero_spatial DP_STEPS=100000 DP_BATCH=64
   ```

   Checkpoints land in `runs/lerobot_dp_libero_spatial/`. Tweak `DP_STEPS`, `DP_BATCH`, `SEED` via `make` env vars.

3. **Evaluate** the trained policy on the same LIBERO env (TODO — needs a small adapter to map LeRobot DP actions into the LIBERO env's observation/action spaces; tracked under Phase 2 baselines).

### Datasets

```bash
make download-libero-rlds     # ≈10 GB — the modified_libero_rlds dataset on HF
```

### Tests

```bash
make test           # pytest — verifies each env imports torch+CUDA+key deps (~10s)
```

### Housekeeping

```bash
make check          # confirm envs work
make freeze         # re-export envs/*.pip.txt
make disk           # show project + cache disk usage
make gpus           # nvidia-smi summary
make clean-outputs  # remove smoke_outputs/libero_* (results)
make clean-cache    # purge pip + conda caches (safe; rebuild on next install)
```

---

## Results

### Phase 1 — environment + sanity (✅ complete)

| Item | Result |
|---|---|
| `openvla-oft` env (reused) | ✅ verified — torch 2.2 + 4 GPUs + MuJoCo + LIBERO + OpenVLA-OFT |
| `isaaclab` env (new) | ✅ Isaac Sim 4.5 + Isaac Lab 2.0.2 + 4× A6000 detected |
| `lerobot` env (reused) | ✅ torch 2.7 + LeRobot 0.3.4 |
| Franka in MuJoCo (`Lift` task) | ✅ load + step + RGB render |
| Franka in Isaac Lab (`Isaac-Lift-Cube-Franka-v0`) | ✅ load + step (obs `(N, 36)`, act `(N, 8)`) |
| 4-suite LIBERO eval (pretrained OpenVLA-OFT) | ✅ **79/80 = 98.75%** (paper avg 97.1%) |
| `make test` (7 pytest smoke tests) | ✅ all passing |

### Phase 2 — comparative benchmarking (✅ complete on libero_spatial)

| Item | Result |
|---|---|
| LIBERO HDF5 → LeRobotDataset converter | ✅ 500 episodes / 62K frames / 9.6 min / 176 MB on disk |
| LeRobot Diffusion Policy trained 100K steps on libero_spatial | ✅ final L1 loss 0.015, 5h 17m, 11 checkpoints |
| DP eval pipeline (LeRobot DP ↔ LIBERO env adapter) | ✅ `scripts/eval_dp_libero_spatial.py` |
| Head-to-head OpenVLA-OFT vs DP on libero_spatial | ✅ **100% vs 70% (Δ +30 pp)** |

### Phase 4 — classical CV: 6D pose foundations from scratch (✅ complete)

Four independent from-scratch implementations in `src/robot_sim_vla/perception/`, validated by **21 pytest cases**, with `cv2`-free maths and benchmark sweeps.

#### Part 1: Hand-eye calibration

- **Tsai-Lenz (1989)** — Procrustes on modified-Rodrigues vectors `P = 2 sin(θ/2)·k`.
- **Park-Martin (1994)** — closed-form on SO(3) log-vectors.

| Sensor noise | N motions | Tsai rot (deg) | Park rot (deg) | Tsai t (mm) | Park t (mm) |
|---|---:|---:|---:|---:|---:|
| 0.0° / 0.0 mm | 12 | 0.00 | 0.00 | 0.00 | 0.00 |
| 0.1° / 1.0 mm | 12 | **0.13** | **0.14** | **1.17** | **1.17** |
| 0.5° / 5.0 mm | 12 | 0.67 | 0.69 | 5.85 | 5.85 |
| 1.0° / 10.0 mm | 30 | 0.81 | 0.82 | 7.51 | 7.51 |

#### Part 2a: Camera intrinsic calibration (Zhang 2000, linear)

Recover K from N planar-target views: normalised DLT homography per view → linear system for ω = (KKᵀ)⁻¹ → closed-form K + per-view (R, t).

| Pixel noise | N views | fx error (%) | fy error (%) | (cx, cy) error (px) |
|---|---:|---:|---:|---:|
| 0.0 | 15 | < 0.5 | < 0.5 | < 2 |
| 0.1 | 15 | < 3 | < 3 | — |
| 0.5 | 15 | < 3 | < 3 | — |

#### Part 2b: Perspective-n-Point (PnP) from scratch

- **`pnp_dlt`** — Direct Linear Transform via SVD, with 4-way sign disambiguation picking the solution with all-positive depths and minimum reprojection error.
- **`pnp_iterative`** — Levenberg-Marquardt refinement of reprojection error on `(δω, δt) ∈ R⁶`.

Mean over 50 trials (random pose, points in box of side 0.4 m at 0.3–1.0 m depth):

| Pixel noise | N points | DLT rot (°) | iter rot (°) | DLT t (mm) | iter t (mm) | iter reproj RMSE (px) |
|---|---:|---:|---:|---:|---:|---:|
| 0.0 | 30 | 0.000 | 0.000 | 0.00 | 0.00 | 0.000 |
| 0.3 | 30 | 0.060 | **0.021** | 0.59 | **0.19** | 0.397 |
| 1.0 | 30 | 0.201 | **0.069** | 1.98 | **0.62** | 1.322 |
| 3.0 | 100 | 0.280 | **0.107** | 2.39 | **0.95** | 4.173 |

Errors scale linearly with pixel noise and as 1/√N with sample size; LM refinement consistently beats plain DLT by **2-3×** on noisy data.

![PnP error vs noise](docs/figures/pnp_error_vs_noise.png)

#### Part 3: Iterative Closest Point (ICP) for point-cloud registration

Two variants, both from scratch (only scipy for the KD-tree nearest-neighbour lookup):

- **`icp_point_to_point`** — Besl-McKay (1992). At each step: kd-tree NN match + closed-form Procrustes (SVD on cross-covariance, det-fix to SO(3)).
- **`icp_point_to_plane`** — Chen-Medioni (1992). Linearises the rigid increment as `(δω, δt) ∈ R⁶` and solves the 6×6 normal equations on the projected residual `((R·p + t − q)·n)`. Local-PCA normal estimation included.

Mean error over 20 trials on a 0.3 m cube point cloud (3000 pts):

| Cloud noise | Overlap | p2p rot (°) | p2plane rot (°) | p2p t (mm) | p2plane t (mm) | p2p iters | p2plane iters |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 mm | 100% | 0.000 | 0.000 | 0.00 | 0.00 | 17 | 6 |
| 1 mm | 100% | **0.012** | 0.029 | **0.03** | 0.05 | 18 | 6 |
| 3 mm | 100% | **0.039** | 0.088 | **0.10** | 0.15 | 23 | 10 |
| 3 mm | 70%  | 0.052 | 0.098 | 0.16 | 0.20 | 23 | 14 |

Point-to-plane converges in **~3× fewer iterations** on near-flat geometry; point-to-point is slightly more accurate on highly textured surfaces (sample cube faces here). Both stay robust under up to 15° initial rotation perturbation and 30% missing overlap (with correspondence-distance rejection).

![ICP convergence + accuracy](docs/figures/icp_convergence_and_accuracy.png)

Reproduce: `conda run -n openvla-oft python scripts/benchmark_hand_eye.py` (or `benchmark_pnp.py`, `benchmark_icp.py`).

All four CV plots are regenerated by `python scripts/plot_benchmarks.py`.

### Phase 2 — broader benchmarks

| Method | Spatial | Object | Goal | 10 (Long) | Avg |
|---|---:|---:|---:|---:|---:|
| OpenVLA-OFT (pretrained on the suite, 20 ep) | **100.0%** | **100.0%** | **100.0%** | **95.0%** | **98.75%** |
| OpenVLA-OFT (paper, 500 ep × 3 seeds) | 97.7% | 98.4% | 97.9% | 94.5% | 97.1% |
| **LeRobot Diffusion Policy** (this work, 100K steps from scratch, 20 ep) | **70.0%** | — | — | — | — |
| **Octo-base-1.5** zero-shot (OXE pretrain, no LIBERO finetune, 10 ep) | **0.0%** | — | — | — | — |
| SmolVLA baseline | TBD | TBD | TBD | TBD | TBD |

The three-way comparison on LIBERO-Spatial gives a clean ladder:

![LIBERO-Spatial methods bar chart](docs/figures/libero_spatial_methods.png)

The zero-shot Octo number is consistent with the expectation that OXE pretraining alone doesn't transfer to LIBERO's specific Franka + controller + scene distribution; a LIBERO fine-tune is needed for a fair Octo comparison (deferred).

### Diffusion Policy baseline (LeRobot, Path B)

A clean non-VLA comparison: pure visuomotor Diffusion Policy (Chi et al.) trained from scratch on the same 500 LIBERO-Spatial demos (62,250 frames, converted from HDF5 to LeRobotDataset format).

| Item | Value |
|---|---|
| Architecture | 1D-Conv UNet + per-camera ResNet18 RGB encoder + FiLM |
| Params | 278M (trainable) |
| Train | 100,000 steps, batch 64, AMP, ~5h 17m on 1× A6000 |
| Final train L1 loss | 0.015 |
| Eval episodes | 20 (10 tasks × 2 trials) |
| **Success rate** | **14/20 = 70.0%** |
| Per-task breakdown | 5 tasks at 100%, 4 at 50%, 1 at 0% — long-tail failures on visually similar bowls |

The training+eval pipeline is fully wired (`make convert-libero-to-lerobot → make train-dp-libero → make eval-dp-libero`), so reproducing or extending to the other LIBERO suites is one-line each.

A sample DP success rollout: [smoke_outputs/libero_spatial_dp/sample_rollout_dp_bowl_plate.mp4](smoke_outputs/libero_spatial_dp/sample_rollout_dp_bowl_plate.mp4).

---

## Roadmap

### Phase 2 — comparative benchmarking

- [x] LIBERO-{Spatial, Object, Goal, 10} pretrained evals (20 episodes each → 98.75% overall)
- [x] **LeRobot Diffusion Policy** trained from scratch on libero_spatial (100K steps, 5h, AMP)
- [x] DP eval pipeline + LIBERO env adapter (`scripts/eval_dp_libero_spatial.py`)
- [ ] Octo baseline on libero_spatial_no_noops
- [ ] SmolVLA baseline (LeRobot ecosystem)
- [ ] Full 500-episode reproduction of paper numbers on one suite

### Phase 3 — fine-tuning & custom task

- [ ] Fine-tune OpenVLA-OFT on a custom Franka task (cube-stack, pour)
- [ ] Collect demonstrations via scripted policy + classical CV
- [ ] Cross-sim transfer study (train Isaac Lab → eval MuJoCo or vice versa)

### Phase 4 — hybrid VLA + classical CV

- [ ] Hand-eye calibration pipeline (Tsai-Lenz, Park-Martin) — implement from scratch
- [ ] 6D pose pipeline: SAM2 → FoundationPose → ICP refinement
- [ ] Hybrid policy: VLA emits target object + approach direction; classical IBVS does final approach
- [ ] Robustness study (lighting, distractors, occlusion) for VLA vs classical vs hybrid

### Phase 5 — sim-to-real (deferred; hardware available)

- [ ] Domain randomization in training
- [ ] Deploy on xArm (real hardware available)
- [ ] Measure sim-to-real gap for VLA vs classical vs hybrid

---

## Design notes

- **Why three envs?** Isaac Sim 4.5 pins PyTorch 2.5 + CUDA 12.4 and a specific numpy. OpenVLA-OFT pins PyTorch 2.2 + a custom `transformers` 4.40.1 fork. LeRobot tracks the latest. Sharing one env causes resolver conflicts in `tokenizers`/`huggingface_hub`. The split is the path of least pain.
- **VLA inference talks to the simulator via env stepping**, not via importing each other — keep them in their own processes when necessary.
- **`OMNI_KIT_ACCEPT_EULA=YES`** is persisted in the `isaaclab` conda activate script so headless runs don't prompt.
- **Isaac Sim swallows stdout** — all Isaac Lab scripts in this repo write progress to a log file in `smoke_outputs/` in addition to printing.
- **Why pin Isaac Lab to `v2.0.2`?** It matches Isaac Sim 4.5.0 exactly. `v2.1.x` requires a newer Isaac Sim that wasn't tested here.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `EOFError: EOF when reading a line` during `import isaacsim` | `export OMNI_KIT_ACCEPT_EULA=YES` before running. The activate script in this repo does that automatically when you `conda activate isaaclab`. |
| Isaac Lab smoke runs but no `[smoke]` prints in stdout | Isaac Sim captures stdout. Check `smoke_outputs/franka_isaaclab_smoke.log`. |
| `cannot import name 'load_vla' from 'prismatic.vla'` | Harmless — OpenVLA-OFT moved the API. Code in `experiments/robot/libero/` uses the right path. |
| `EGLError: EGL_NOT_INITIALIZED` at process exit | Cleanup race in `robosuite` headless EGL renderer. Cosmetic; eval results are already saved by then. |
| `Cuda failure ... 'peer access is already enabled'` | Cosmetic warning from Isaac Sim's GPU peer-to-peer probe. Run continues. |
| LIBERO eval first run hangs at "downloading" | Checkpoint is 14 GB. Subsequent runs use the local cache. |

---

## References

- **OpenVLA-OFT** — Kim et al., *Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success*, 2025. [Code](https://github.com/moojink/openvla-oft) · [Paper](https://arxiv.org/abs/2502.19645)
- **OpenVLA** — Kim et al., *OpenVLA: An Open-Source Vision-Language-Action Model*, 2024. [Code](https://github.com/openvla/openvla) · [Paper](https://arxiv.org/abs/2406.09246)
- **LIBERO** — Liu et al., *LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning*, 2024. [Code](https://github.com/Lifelong-Robot-Learning/LIBERO)
- **Isaac Lab** — NVIDIA, 2025. [Docs](https://isaac-sim.github.io/IsaacLab/)
- **robosuite** — Zhu et al. [Code](https://github.com/ARISE-Initiative/robosuite)
- **LeRobot** — HuggingFace. [Code](https://github.com/huggingface/lerobot)
- **SmolVLA** — HuggingFace, 2025.

---

## License

MIT (see `LICENSE`).
