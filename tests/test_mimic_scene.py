"""Stack scene in MuJoCo Warp with joint-PD replay (#3). Runs in .venv-mjw only."""

import subprocess
import sys

import pytest

mjw = pytest.importorskip("mujoco_warp")

import numpy as np  # noqa: E402

from rl_lab.mimic import scene  # noqa: E402

# demo_0 measures max 6.8 / mean 1.7 mm, the max while closing (rl_lab/mimic/data/nominal_tracking_stack.json).
GRIPPER_MAX_MM, GRIPPER_MEAN_MM = 8.0, 2.5


def test_mimic_and_shared_modules_import_without_genesis():
    code = (
        "import sys, rl_lab.geometry, rl_lab.superquadrics, rl_lab.rl.ppo, rl_lab.rl.evaluation, rl_lab.mimic.scene; "
        "assert 'genesis' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.fixture(scope="module")
def stack_model():
    if not scene.DEMO_FILES["stack"].exists() or not scene.ROBOSUITE_ASSETS.exists():
        pytest.skip("MimicGen Stack demos or robosuite assets not downloaded")
    return scene.load_demo_model(scene.DEMO_FILES["stack"], "demo_0")


def test_stack_model_loads_into_mujoco_warp_with_seven_arm_and_one_gripper_actuator(stack_model):
    mjw.put_model(stack_model)
    assert stack_model.nu == 8


def test_one_gripper_command_drives_both_fingers_in_mirror(stack_model):
    states = scene.demo_states(stack_model, scene.DEMO_FILES["stack"], "demo_0")
    ref = scene.robot_reference(stack_model, states)
    ctrl = np.tile(np.append(ref.arm[0], 0.01), (20, 1))
    sim = scene.simulate(stack_model, states.qpos[0], states.qvel[0], ctrl)
    fingers = sim.qpos[-1, scene.joint_qpos_ids(stack_model, scene.FINGER_JOINTS)]
    assert fingers[0] == pytest.approx(-fingers[1], abs=1e-4)
    # Finger frictionloss (1 N) leaves ~1 mm steady-state error, as in robosuite.
    assert fingers[0] == pytest.approx(0.01, abs=1.5e-3)


def test_joint_pd_replay_tracks_the_robot_reference_within_a_few_degrees(stack_model):
    states = scene.demo_states(stack_model, scene.DEMO_FILES["stack"], "demo_0")
    ctrl = scene.replay_ctrl(scene.robot_reference(stack_model, states))
    sim = scene.simulate(stack_model, states.qpos[0], states.qvel[0], ctrl)
    error = scene.tracking_error(stack_model, states, sim)
    assert error.arm_deg.max() < 4.0
    assert error.arm_deg.mean() < 1.0
    assert error.gripper_mm.max() < GRIPPER_MAX_MM
    assert error.gripper_mm.mean() < GRIPPER_MEAN_MM


# ── Object tracking error (#7) ──


def test_object_tracking_error_returns_per_body_pos_and_ori_and_ee(stack_model):
    states = scene.demo_states(stack_model, scene.DEMO_FILES["stack"], "demo_0")
    ctrl = scene.replay_ctrl(scene.robot_reference(stack_model, states))
    sim = scene.simulate(stack_model, states.qpos[0], states.qvel[0], ctrl)
    movable = ["cubeA_main", "cubeB_main"]
    err = scene.object_tracking_error(stack_model, states, sim, movable)
    T = len(sim.qpos)
    # One entry per Movable body.
    assert set(err.obj_pos_m.keys()) == set(movable)
    assert set(err.obj_ori_rad.keys()) == set(movable)
    for name in movable:
        assert err.obj_pos_m[name].shape == (T,)
        assert err.obj_ori_rad[name].shape == (T,)
    assert err.ee_pos_m.shape == (T,)


def test_object_tracking_error_is_small_on_nominal_replay(stack_model):
    """Replaying the Robot reference should keep objects close to their demo trajectory."""
    states = scene.demo_states(stack_model, scene.DEMO_FILES["stack"], "demo_0")
    ctrl = scene.replay_ctrl(scene.robot_reference(stack_model, states))
    sim = scene.simulate(stack_model, states.qpos[0], states.qvel[0], ctrl)
    movable = ["cubeA_main", "cubeB_main"]
    err = scene.object_tracking_error(stack_model, states, sim, movable)
    for name in movable:
        assert err.obj_pos_m[name].max() < 0.05, f"{name} pos error too large"
        assert err.obj_ori_rad[name].max() < 0.8, f"{name} ori error too large"
    assert err.ee_pos_m.max() < 0.15, "EE pos error too large"
