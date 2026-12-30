"""Reference pipeline for MimicGen core D0 demos (#5). Runs in .venv-mjw only."""

from pathlib import Path

import numpy as np
import pytest

mjw = pytest.importorskip("mujoco_warp")

from rl_lab.mimic import scene  # noqa: E402
from rl_lab.mimic import references  # noqa: E402

CORE_ROOT = Path.home() / "data" / "mimicgen" / "core"
STACK_D0 = CORE_ROOT / "stack_d0.hdf5"


@pytest.fixture(scope="module")
def stack_model():
    if not STACK_D0.exists() or not scene.ROBOSUITE_ASSETS.exists():
        pytest.skip("MimicGen core D0 Stack or robosuite assets not downloaded")
    return scene.load_demo_model(STACK_D0, "demo_0")


# ── Seam A: single-demo reference extraction ──


def test_object_reference_has_one_entry_per_movable(stack_model):
    states = scene.demo_states(stack_model, STACK_D0, "demo_0")
    obj_ref = references.object_reference(stack_model, states)
    # Stack has two Movable objects: cubeA and cubeB.
    assert set(obj_ref.keys()) == {"cubeA_main", "cubeB_main"}


def test_object_reference_pose_shape_matches_timesteps(stack_model):
    states = scene.demo_states(stack_model, STACK_D0, "demo_0")
    obj_ref = references.object_reference(stack_model, states)
    T = len(states.qpos)
    for name, pose in obj_ref.items():
        assert pose.shape == (T, 7), f"{name}: expected ({T}, 7), got {pose.shape}"


def test_object_reference_positions_match_qpos(stack_model):
    """Positions come directly from the free-joint qpos (MuJoCo stores [pos3, wxyz_quat])."""
    states = scene.demo_states(stack_model, STACK_D0, "demo_0")
    obj_ref = references.object_reference(stack_model, states)
    cubeA_qposadr = stack_model.jnt_qposadr[stack_model.joint("cubeA_joint0").id]
    np.testing.assert_allclose(obj_ref["cubeA_main"][:, :3], states.qpos[:, cubeA_qposadr : cubeA_qposadr + 3])


def test_object_reference_quaternions_are_wxyz(stack_model):
    """The reference stores quaternions in MuJoCo's native wxyz order."""
    states = scene.demo_states(stack_model, STACK_D0, "demo_0")
    obj_ref = references.object_reference(stack_model, states)
    cubeA_qposadr = stack_model.jnt_qposadr[stack_model.joint("cubeA_joint0").id]
    np.testing.assert_allclose(obj_ref["cubeA_main"][:, 3:7], states.qpos[:, cubeA_qposadr + 3 : cubeA_qposadr + 7])


# ── Seam B: full pipeline ──


def test_movable_fixture_classification_matches_free_joints(stack_model):
    info = references.task_scene_info(stack_model, STACK_D0)
    assert set(info.movable) == {"cubeA_main", "cubeB_main"}
    assert info.fixture == []
    assert info.parked == []


def test_build_references_produces_correct_split(stack_model):
    ref_set = references.build_references("stack", STACK_D0)
    assert len(ref_set.train) == 900
    assert len(ref_set.held_out) == 100
    # Disjoint
    train_ids = {r.demo for r in ref_set.train}
    held_out_ids = {r.demo for r in ref_set.held_out}
    assert train_ids.isdisjoint(held_out_ids)
    assert len(train_ids | held_out_ids) == 1000


def test_split_is_deterministic(stack_model):
    a = references.build_references("stack", STACK_D0)
    b = references.build_references("stack", STACK_D0)
    assert [r.demo for r in a.train] == [r.demo for r in b.train]
    assert [r.demo for r in a.held_out] == [r.demo for r in b.held_out]


def test_each_reference_has_robot_and_object(stack_model):
    ref_set = references.build_references("stack", STACK_D0)
    r = ref_set.train[0]
    assert isinstance(r.robot, scene.RobotReference)
    assert r.robot.arm.shape[1] == 7
    assert set(r.objects.keys()) == {"cubeA_main", "cubeB_main"}


def test_cache_round_trip(stack_model, tmp_path):
    ref_set = references.build_references("stack", STACK_D0)
    cache = tmp_path / "stack_d0_refs.h5"
    references.save_references(ref_set, cache)
    loaded = references.load_references(cache)
    assert len(loaded.train) == len(ref_set.train)
    assert len(loaded.held_out) == len(ref_set.held_out)
    # Spot-check first reference
    orig = ref_set.train[0]
    back = loaded.train[0]
    assert orig.demo == back.demo
    np.testing.assert_array_equal(orig.robot.arm, back.robot.arm)
    np.testing.assert_array_equal(orig.robot.gripper, back.robot.gripper)
    for name in orig.objects:
        np.testing.assert_array_equal(orig.objects[name], back.objects[name])


# ── Seam C: feasibility filter (#7) ──


def test_check_feasibility_returns_bool_mask_over_all_refs(stack_model):
    ref_set = references.build_references("stack", STACK_D0)
    # Check a small subset to keep the test fast.
    small = references.ReferenceSet(
        ref_set.task, ref_set.scene_info, ref_set.train[:2], ref_set.held_out[:1],
    )
    feasible = references.check_feasibility(small, STACK_D0)
    assert feasible.dtype == bool
    assert feasible.shape == (3,)  # 2 train + 1 held_out


def test_nominal_stack_demos_are_feasible(stack_model):
    """The first few Stack demos should replay without tripping the thresholds."""
    ref_set = references.build_references("stack", STACK_D0)
    small = references.ReferenceSet(
        ref_set.task, ref_set.scene_info, ref_set.train[:3], [],
    )
    feasible = references.check_feasibility(small, STACK_D0)
    assert feasible.all(), f"expected all feasible, got {feasible}"


def test_feasible_mask_persists_through_save_load(stack_model, tmp_path):
    ref_set = references.build_references("stack", STACK_D0)
    small = references.ReferenceSet(
        ref_set.task, ref_set.scene_info, ref_set.train[:2], ref_set.held_out[:1],
    )
    feasible = references.check_feasibility(small, STACK_D0)
    with_mask = small._replace(feasible=feasible)
    cache = tmp_path / "feasible_test.h5"
    references.save_references(with_mask, cache)
    loaded = references.load_references(cache)
    assert loaded.feasible is not None
    np.testing.assert_array_equal(loaded.feasible, feasible)
