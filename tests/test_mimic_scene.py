"""Stack scene in MuJoCo Warp with joint-PD replay (#3). Runs in .venv-mjw only."""

import subprocess
import sys

import pytest

mjw = pytest.importorskip("mujoco_warp")

import numpy as np  # noqa: E402

from rl_lab.mimic import scene  # noqa: E402


def test_mimic_and_shared_modules_import_without_genesis():
    code = (
        "import sys, rl_lab.geometry, rl_lab.superquadrics, rl_lab.mimic.scene; "
        "assert 'genesis' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.fixture(scope="module")
def stack():
    if not scene.DEMO_FILES["stack"].exists() or not scene.ROBOSUITE_ASSETS.exists():
        pytest.skip("MimicGen Stack demos or robosuite assets not downloaded")
    return scene.load_demo_model(scene.DEMO_FILES["stack"], "demo_0")


def test_stack_model_loads_into_mujoco_warp_with_seven_arm_and_one_gripper_actuator(stack):
    mjw.put_model(stack)
    assert stack.nu == 8


def test_one_gripper_command_drives_both_fingers_in_mirror(stack):
    ref = scene.robot_reference(stack, scene.DEMO_FILES["stack"], "demo_0")
    ctrl = np.tile(np.append(ref.arm[0], 0.01), (20, 1))
    qpos = scene.simulate(stack, ref.qpos[0], ref.qvel[0], ctrl)
    fingers = qpos[-1, scene.joint_qpos_ids(stack, scene.FINGER_JOINTS)]
    assert fingers[0] == pytest.approx(-fingers[1], abs=1e-4)
    # Finger frictionloss (1 N) leaves ~1 mm steady-state error, as in robosuite.
    assert fingers[0] == pytest.approx(0.01, abs=1.5e-3)


def test_joint_pd_replay_tracks_the_robot_reference_within_a_few_degrees(stack):
    ref = scene.robot_reference(stack, scene.DEMO_FILES["stack"], "demo_0")
    qpos = scene.simulate(stack, ref.qpos[0], ref.qvel[0], scene.replay_ctrl(ref))
    error = np.rad2deg(np.abs(qpos[:, scene.joint_qpos_ids(stack, scene.ARM_JOINTS)] - ref.arm[1:]))
    assert error.max() < 4.0
    assert error.mean() < 1.0
