#!/usr/bin/env bash
# Sanity check: run pretrained OpenVLA-OFT on LIBERO-Spatial with few trials.
# Default eval is 500 trials (10 tasks × 50 episodes). We use 2 trials/task = 20 total.
set -euo pipefail

REPO_DIR="/home/trung/trung_workdir/remote_dir/openvla-oft"
PY="/home/trung/miniconda3/envs/openvla-oft/bin/python"
OUT_DIR="/home/trung/trung_workdir/robot_sim_vla/smoke_outputs/libero_spatial_pretrained"
mkdir -p "$OUT_DIR"

cd "$REPO_DIR"
exec "$PY" experiments/robot/libero/run_libero_eval.py \
    --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial \
    --task_suite_name libero_spatial \
    --num_trials_per_task 2 \
    --local_log_dir "$OUT_DIR"
