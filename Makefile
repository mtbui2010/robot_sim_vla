# robot_sim_vla — Makefile
# All targets assume conda is installed at ~/miniconda3 and the three envs exist:
#   - openvla-oft  (MuJoCo + LIBERO + robosuite + OpenVLA-OFT)
#   - isaaclab     (Isaac Sim 4.5 + Isaac Lab 2.0.2)
#   - lerobot      (LeRobot ecosystem + SmolVLA)
#
# Use `make help` to list targets.

SHELL          := /bin/bash
.SHELLFLAGS    := -eu -o pipefail -c
.DEFAULT_GOAL  := help

# ───── Paths ─────
REPO_DIR       := $(abspath $(CURDIR))
SMOKE_DIR      := $(REPO_DIR)/smoke_outputs
ENVS_DIR       := $(REPO_DIR)/envs
SCRIPTS_DIR    := $(REPO_DIR)/scripts
REMOTE_DIR     := /home/trung/trung_workdir/remote_dir
OPENVLA_OFT    := $(REMOTE_DIR)/openvla-oft
ISAACLAB       := $(REMOTE_DIR)/IsaacLab

# ───── Conda env python binaries ─────
PY_OFT         := $(HOME)/miniconda3/envs/openvla-oft/bin/python
PY_ISAAC       := $(HOME)/miniconda3/envs/isaaclab/bin/python
PY_LEROBOT     := $(HOME)/miniconda3/envs/lerobot/bin/python
PIP_OFT        := $(HOME)/miniconda3/envs/openvla-oft/bin/pip
PIP_ISAAC      := $(HOME)/miniconda3/envs/isaaclab/bin/pip
PIP_LEROBOT    := $(HOME)/miniconda3/envs/lerobot/bin/pip

# ───── Eval hyperparameters ─────
NUM_TRIALS     ?= 2          # trials per task; paper uses 50
SEED           ?= 7

# ───── Help ─────

.PHONY: help
help:  ## Show this help message
	@printf "\n\033[1mrobot_sim_vla — Makefile targets\033[0m\n\n"
	@awk 'BEGIN {FS = ":.*?## "} \
	     /^[a-zA-Z0-9_-]+:.*?## / { printf "  \033[36m%-28s\033[0m %s\n", $$1, $$2 } \
	     /^# ───── / { printf "\n\033[1m%s\033[0m\n", substr($$0, 3) }' $(MAKEFILE_LIST)
	@printf "\nVariables you can override:\n"
	@printf "  \033[33mNUM_TRIALS\033[0m=2     trials per LIBERO task (paper default: 50)\n"
	@printf "  \033[33mSEED\033[0m=7           random seed\n\n"

# ───── Quickstart ─────

.PHONY: run
run: smoke eval-libero-spatial  ## Default: run both smoke tests + LIBERO-spatial sanity

.PHONY: check
check:  ## Check that conda envs and key packages are available
	@echo "=== Conda envs ==="
	@conda env list | grep -E "openvla-oft|isaaclab|lerobot" || (echo "MISSING ENVS"; exit 1)
	@echo ""
	@echo "=== openvla-oft env ==="
	@$(PY_OFT) -c "import torch, mujoco, robosuite, libero; print(f'  torch={torch.__version__} cuda={torch.cuda.is_available()} mujoco={mujoco.__version__} robosuite={robosuite.__version__}')"
	@echo ""
	@echo "=== isaaclab env ==="
	@OMNI_KIT_ACCEPT_EULA=YES $(PY_ISAAC) -c "import torch, isaacsim; print(f'  torch={torch.__version__} cuda={torch.cuda.is_available()} isaacsim=4.5.0')"
	@echo ""
	@echo "=== lerobot env ==="
	@$(PY_LEROBOT) -c "import torch, lerobot; print(f'  torch={torch.__version__} cuda={torch.cuda.is_available()} lerobot={lerobot.__version__}')"

# ───── Smoke tests ─────

.PHONY: smoke
smoke: smoke-mujoco smoke-isaaclab  ## Run both Franka smoke tests

.PHONY: smoke-mujoco
smoke-mujoco:  ## Load Franka in MuJoCo (via robosuite) and save render
	@mkdir -p $(SMOKE_DIR)
	$(PY_OFT) $(SCRIPTS_DIR)/smoke_franka_mujoco.py
	@echo "  -> $(SMOKE_DIR)/franka_mujoco_frontview.png"

.PHONY: smoke-isaaclab
smoke-isaaclab:  ## Load Franka in Isaac Lab and step the env
	@mkdir -p $(SMOKE_DIR)
	OMNI_KIT_ACCEPT_EULA=YES $(PY_ISAAC) $(SCRIPTS_DIR)/smoke_franka_isaaclab.py
	@echo "  -> $(SMOKE_DIR)/franka_isaaclab_smoke.log"

# ───── LIBERO eval (pretrained OpenVLA-OFT) ─────

LIBERO_EVAL_BASE = cd $(OPENVLA_OFT) && $(PY_OFT) experiments/robot/libero/run_libero_eval.py \
    --num_trials_per_task $(NUM_TRIALS) \
    --seed $(SEED) \
    --local_log_dir $(SMOKE_DIR)

.PHONY: eval-libero-spatial
eval-libero-spatial:  ## Eval pretrained OpenVLA-OFT on libero_spatial (NUM_TRIALS per task)
	@mkdir -p $(SMOKE_DIR)/libero_spatial_pretrained
	$(LIBERO_EVAL_BASE)/libero_spatial_pretrained \
	    --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial \
	    --task_suite_name libero_spatial

.PHONY: eval-libero-object
eval-libero-object:  ## Eval pretrained OpenVLA-OFT on libero_object
	@mkdir -p $(SMOKE_DIR)/libero_object_pretrained
	$(LIBERO_EVAL_BASE)/libero_object_pretrained \
	    --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-object \
	    --task_suite_name libero_object

.PHONY: eval-libero-goal
eval-libero-goal:  ## Eval pretrained OpenVLA-OFT on libero_goal
	@mkdir -p $(SMOKE_DIR)/libero_goal_pretrained
	$(LIBERO_EVAL_BASE)/libero_goal_pretrained \
	    --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-goal \
	    --task_suite_name libero_goal

.PHONY: eval-libero-10
eval-libero-10:  ## Eval pretrained OpenVLA-OFT on libero_10 (Long)
	@mkdir -p $(SMOKE_DIR)/libero_10_pretrained
	$(LIBERO_EVAL_BASE)/libero_10_pretrained \
	    --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-10 \
	    --task_suite_name libero_10

.PHONY: eval-libero-all
eval-libero-all: eval-libero-spatial eval-libero-object eval-libero-goal eval-libero-10  ## Eval all 4 LIBERO suites

# ───── Datasets ─────

.PHONY: download-libero-rlds
download-libero-rlds:  ## Download LIBERO RLDS datasets (modified_libero_rlds, ~10GB)
	$(PY_OFT) $(OPENVLA_OFT)/scripts/extern/download_libero_db.py

LEROBOT_DATA_ROOT ?= $(HOME)/lerobot_data
LIBERO_HDF5_ROOT  := $(REMOTE_DIR)/LIBERO/libero/datasets

.PHONY: convert-libero-to-lerobot
convert-libero-to-lerobot:  ## Convert LIBERO HDF5 -> LeRobotDataset for given SUITE (default libero_spatial)
	$(PY_LEROBOT) -m robot_sim_vla.datasets.libero_to_lerobot \
	    --src $(LIBERO_HDF5_ROOT)/$(SUITE) \
	    --repo-id libero_local/$(SUITE) \
	    --root $(LEROBOT_DATA_ROOT)/$(SUITE) \
	    --overwrite

SUITE ?= libero_spatial

# ───── LeRobot Diffusion Policy training (Path B baseline) ─────

DP_OUTPUT_DIR := $(REPO_DIR)/runs/lerobot_dp_$(SUITE)
DP_STEPS      ?= 100000
DP_BATCH      ?= 64
DP_SAVE_FREQ  ?= 10000
DP_LOG_FREQ   ?= 500

.PHONY: clean-dp-output
clean-dp-output:  ## Remove the DP training output dir (so `train-dp-libero` can restart fresh)
	rm -rf $(DP_OUTPUT_DIR)
	@echo "  -> cleaned $(DP_OUTPUT_DIR)"

.PHONY: eval-dp-libero
eval-dp-libero:  ## Eval trained DP checkpoint on libero_spatial (stub — see scripts/eval_dp_libero_spatial.py)
	$(PY_OFT) $(SCRIPTS_DIR)/eval_dp_libero_spatial.py \
	    --checkpoint $(DP_OUTPUT_DIR)/checkpoints/last/pretrained_model \
	    --task-suite-name $(SUITE) \
	    --num-trials-per-task $(NUM_TRIALS) \
	    --out $(SMOKE_DIR)/$(SUITE)_dp/

.PHONY: train-dp-libero
train-dp-libero:  ## Train LeRobot Diffusion Policy on the converted LeRobotDataset (SUITE=libero_spatial)
	$(PY_LEROBOT) $(REMOTE_DIR)/lerobot/src/lerobot/scripts/train.py \
	    --policy.type=diffusion \
	    --policy.push_to_hub=false \
	    --policy.crop_shape="[112,112]" \
	    --policy.use_separate_rgb_encoder_per_camera=true \
	    --policy.use_amp=true \
	    --dataset.repo_id=libero_local/$(SUITE) \
	    --dataset.root=$(LEROBOT_DATA_ROOT)/$(SUITE) \
	    --output_dir=$(DP_OUTPUT_DIR) \
	    --batch_size=$(DP_BATCH) \
	    --steps=$(DP_STEPS) \
	    --save_freq=$(DP_SAVE_FREQ) \
	    --log_freq=$(DP_LOG_FREQ) \
	    --seed=$(SEED) \
	    --num_workers=8 \
	    --wandb.enable=false

# ───── Fine-tuning (placeholders, long-running) ─────

# Print-only targets: training is a multi-hour job, so the Makefile just prints
# the recommended command. Copy-paste to run, after reviewing.

.PHONY: train-dp-libero-spatial-help
train-dp-libero-spatial-help:  ## Print 2 paths for training a Diffusion Policy baseline on libero_spatial
	@REPO_ROOT=$(REPO_DIR) REPO_REMOTE=$(REMOTE_DIR) PY_LEROBOT=$(PY_LEROBOT) envsubst < $(SCRIPTS_DIR)/help_train_dp.txt

.PHONY: finetune-libero-spatial-help
finetune-libero-spatial-help:  ## Print the recommended OpenVLA-OFT fine-tune command (L1 head)
	@REPO_ROOT=$(REPO_DIR) REPO_REMOTE=$(REMOTE_DIR) envsubst < $(SCRIPTS_DIR)/help_finetune_libero.txt

# ───── Housekeeping ─────

.PHONY: freeze
freeze:  ## Export pip freeze for each env to envs/
	@mkdir -p $(ENVS_DIR)
	$(PIP_OFT) freeze > $(ENVS_DIR)/openvla-oft.pip.txt
	$(PIP_ISAAC) freeze > $(ENVS_DIR)/isaaclab.pip.txt
	$(PIP_LEROBOT) freeze > $(ENVS_DIR)/lerobot.pip.txt
	@wc -l $(ENVS_DIR)/*.pip.txt

.PHONY: install-package
install-package:  ## Install robot_sim_vla as editable into all 3 envs
	$(PIP_OFT)     install -e $(REPO_DIR)
	$(PIP_LEROBOT) install -e $(REPO_DIR)
	@echo "(skipping isaaclab env — Isaac Sim has tight torch pin; can install if needed)"

.PHONY: clean-outputs
clean-outputs:  ## Remove smoke_outputs and rollout videos
	rm -rf $(SMOKE_DIR)/libero_*/*.mp4 $(SMOKE_DIR)/libero_*/EVAL-*.txt
	@echo "  -> cleaned $(SMOKE_DIR)/libero_*"

.PHONY: clean-cache
clean-cache:  ## Clean pip + conda caches (safe; auto-rebuilt)
	pip cache purge || true
	conda clean -a -y || true

.PHONY: disk
disk:  ## Show disk usage of project + caches
	@echo "=== Project ==="; du -sh $(REPO_DIR)
	@echo "=== HF cache ==="; du -sh $(HOME)/.cache/huggingface
	@echo "=== pip cache ==="; du -sh $(HOME)/.cache/pip 2>/dev/null || true
	@echo "=== conda envs ==="; du -sh $(HOME)/miniconda3/envs/*
	@echo "=== Free ==="; df -h /home | tail -1

# ───── Tests ─────

.PHONY: test
test:  ## Run pytest smoke tests (verifies envs + package importable)
	$(PY_OFT) -m pytest tests/ -v --tb=short

# ───── Info ─────

.PHONY: gpus
gpus:  ## Show GPU status
	@nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
