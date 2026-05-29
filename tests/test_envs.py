"""Sanity tests for the three conda envs and the package itself.

Run with:  pytest tests/ -v

Each test is intentionally tiny — these are smoke checks that the imports
work and CUDA is visible, not unit tests of model behavior.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
ENV_PREFIX = Path.home() / "miniconda3" / "envs"


def _run_in_env(env: str, code: str) -> tuple[int, str, str]:
    py = ENV_PREFIX / env / "bin" / "python"
    if not py.exists():
        pytest.skip(f"conda env '{env}' not found at {py}")
    proc = subprocess.run(
        [str(py), "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        env={"OMNI_KIT_ACCEPT_EULA": "YES", "PATH": "/usr/bin:/bin"},
    )
    return proc.returncode, proc.stdout, proc.stderr


def test_package_importable_from_current_python() -> None:
    """robot_sim_vla can be imported wherever pytest is launched from."""
    sys.path.insert(0, str(REPO_ROOT / "src"))
    import robot_sim_vla  # noqa: F401
    assert robot_sim_vla.__version__


@pytest.mark.parametrize("env", ["openvla-oft", "isaaclab", "lerobot"])
def test_env_has_torch_with_cuda(env: str) -> None:
    """Each env imports torch and sees the GPU."""
    code = "import torch; assert torch.cuda.is_available(); print(torch.cuda.device_count())"
    rc, out, err = _run_in_env(env, code)
    assert rc == 0, f"{env} import failed:\n{err}"
    assert int(out.strip()) >= 1


def test_openvla_oft_env_has_libero_and_mujoco() -> None:
    code = "import mujoco, robosuite, libero; print(mujoco.__version__, robosuite.__version__)"
    rc, out, err = _run_in_env("openvla-oft", code)
    assert rc == 0, err


def test_isaaclab_env_has_isaacsim() -> None:
    code = "import isaacsim; print('ok')"
    rc, out, err = _run_in_env("isaaclab", code)
    assert rc == 0, err


def test_lerobot_env_has_lerobot() -> None:
    code = "import lerobot; print(lerobot.__version__)"
    rc, out, err = _run_in_env("lerobot", code)
    assert rc == 0, err
