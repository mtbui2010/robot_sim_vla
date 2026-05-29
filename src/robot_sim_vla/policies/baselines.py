"""Non-VLA baselines we plan to evaluate alongside OpenVLA-OFT.

Each baseline gets:
1. A training entry point (see Makefile targets `make train-<name>-libero-*`).
2. An evaluation wrapper that adapts the policy to the LIBERO env's
   robosuite-style observation/action interface.

Status:
- Diffusion Policy (LeRobot): TODO — needs LIBERO HDF5 → LeRobotDataset converter.
- Diffusion Policy (OpenVLA-OFT diffusion head): ready — toggle `--use_diffusion True`
  in the upstream fine-tune script (see Makefile `train-openvla-oft-dp-head-help`).
- Octo: TODO — pretrained checkpoint + LIBERO env wrapper.
- SmolVLA: TODO — LeRobot training + LIBERO env wrapper.

This file is a placeholder until baselines are wired up. Future commits will:
- Add a `LiberoDiffusionPolicyAdapter` class that takes a LeRobot DP checkpoint
  and emits actions in LIBERO's 7-DoF format.
- Add `train_diffusion_policy_libero_spatial()` entry.
"""
from __future__ import annotations

BASELINES = ("diffusion_policy", "octo", "smolvla")
