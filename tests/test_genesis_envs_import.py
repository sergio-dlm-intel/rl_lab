"""The Genesis track does not pull in MuJoCo Warp (#3). Runs in the Genesis venv."""

import importlib.util
import subprocess
import sys

import pytest


@pytest.mark.skipif(importlib.util.find_spec("genesis") is None, reason="Genesis not installed")
def test_genesis_envs_import_without_mujoco_warp():
    code = (
        "import sys, rl_lab.envs.genesis_pick_cube, rl_lab.envs.genesis_place_drill; "
        "leaked = {'mujoco_warp', 'warp'} & set(sys.modules); assert not leaked, leaked"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
