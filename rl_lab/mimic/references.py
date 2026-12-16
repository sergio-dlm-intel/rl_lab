"""Reference pipeline: extract Robot + Object references from MimicGen demos (#5)."""

from pathlib import Path
from typing import NamedTuple

import h5py
import mujoco
import numpy as np

from rl_lab.mimic import scene


class Reference(NamedTuple):
    demo: str
    robot: scene.RobotReference
    objects: dict[str, np.ndarray]  # body_name -> (T, 7) pose [pos3, wxyz_quat]


class SceneInfo(NamedTuple):
    movable: list[str]  # body names whose pose varies across demos
    fixture: list[str]  # free-joint bodies whose pose never changes
    parked: list[str]  # bodies at implausible positions (removed from scene)


class ReferenceSet(NamedTuple):
    task: str
    scene_info: SceneInfo
    train: list[Reference]
    held_out: list[Reference]


PARKED_THRESHOLD = 5.0  # metres; bodies beyond this are parked out of scene


def _free_joint_bodies(model: mujoco.MjModel) -> list[tuple[str, str, int]]:
    """Return (joint_name, body_name, qposadr) for every free joint."""
    result = []
    for i in range(model.njnt):
        if model.jnt_type[i] == 0:
            body = model.body(model.jnt_bodyid[i]).name
            result.append((model.joint(i).name, body, model.jnt_qposadr[i]))
    return result


def object_reference(model: mujoco.MjModel, states: scene.SimStates) -> dict[str, np.ndarray]:
    """Extract (T, 7) pose [pos3, wxyz_quat] for each free-joint body, excluding parked."""
    refs = {}
    for _, body_name, qposadr in _free_joint_bodies(model):
        pos0 = states.qpos[0, qposadr : qposadr + 3]
        if np.any(np.abs(pos0) > PARKED_THRESHOLD):
            continue
        refs[body_name] = states.qpos[:, qposadr : qposadr + 7].copy()
    return refs


def task_scene_info(model: mujoco.MjModel, demo_file: Path, n_check: int = 10) -> SceneInfo:
    """Classify free-joint bodies as Movable, Fixture, or parked by inspecting demos."""
    free = _free_joint_bodies(model)
    parked, candidates = [], []
    with h5py.File(demo_file, "r") as f:
        demos = sorted(f["data"].keys())[:n_check]
        for _, body_name, qposadr in free:
            pos0 = scene.demo_states(model, demo_file, demos[0]).qpos[0, qposadr : qposadr + 3]
            if np.any(np.abs(pos0) > PARKED_THRESHOLD):
                parked.append(body_name)
                continue
            candidates.append((body_name, qposadr))

    # A body is Movable if its pose changes within any demo; Fixture otherwise.
    movable, fixture = [], []
    for body_name, qposadr in candidates:
        moved = False
        for demo_name in demos:
            states = scene.demo_states(model, demo_file, demo_name)
            poses = states.qpos[:, qposadr : qposadr + 7]
            if np.linalg.norm(poses[-1, :3] - poses[0, :3]) > 0.005:
                moved = True
                break
        (movable if moved else fixture).append(body_name)

    return SceneInfo(movable, fixture, parked)


def build_references(task: str, demo_file: Path) -> ReferenceSet:
    """Build the full reference set with a deterministic 900/100 split."""
    with h5py.File(demo_file, "r") as f:
        demo_names = sorted(f["data"].keys())
    model = scene.load_demo_model(demo_file, demo_names[0])
    info = task_scene_info(model, demo_file)

    refs = []
    for demo_name in demo_names:
        states = scene.demo_states(model, demo_file, demo_name)
        robot = scene.robot_reference(model, states)
        objects = {}
        for body_name in info.movable:
            for _, bn, qposadr in _free_joint_bodies(model):
                if bn == body_name:
                    objects[body_name] = states.qpos[:, qposadr : qposadr + 7].copy()
                    break
        refs.append(Reference(demo_name, robot, objects))

    rng = np.random.default_rng(seed=0)
    indices = rng.permutation(len(refs))
    split = len(refs) - 100
    train = [refs[i] for i in sorted(indices[:split])]
    held_out = [refs[i] for i in sorted(indices[split:])]

    return ReferenceSet(task, info, train, held_out)


def save_references(ref_set: ReferenceSet, path: Path) -> None:
    """Save a ReferenceSet to a compressed npz file."""
    arrays = {
        "task": np.array(ref_set.task),
        "movable": np.array(ref_set.scene_info.movable),
        "fixture": np.array(ref_set.scene_info.fixture),
        "parked": np.array(ref_set.scene_info.parked),
    }
    for split_name, refs in [("train", ref_set.train), ("held_out", ref_set.held_out)]:
        arrays[f"{split_name}_demos"] = np.array([r.demo for r in refs])
        arrays[f"{split_name}_arm"] = np.array([r.robot.arm for r in refs], dtype=object)
        arrays[f"{split_name}_gripper"] = np.array([r.robot.gripper for r in refs], dtype=object)
        for body in ref_set.scene_info.movable:
            arrays[f"{split_name}_{body}"] = np.array([r.objects[body] for r in refs], dtype=object)

    np.savez_compressed(path, **arrays)


def load_references(path: Path) -> ReferenceSet:
    """Load a ReferenceSet from an npz file."""
    data = np.load(path, allow_pickle=True)
    task = str(data["task"])
    info = SceneInfo(
        list(data["movable"]),
        list(data["fixture"]),
        list(data["parked"]),
    )
    refs = {}
    for split_name in ("train", "held_out"):
        demo_names = data[f"{split_name}_demos"]
        arms = data[f"{split_name}_arm"]
        grippers = data[f"{split_name}_gripper"]
        split_refs = []
        for i, demo_name in enumerate(demo_names):
            robot = scene.RobotReference(arms[i], grippers[i])
            objects = {body: data[f"{split_name}_{body}"][i] for body in info.movable}
            split_refs.append(Reference(str(demo_name), robot, objects))
        refs[split_name] = split_refs

    return ReferenceSet(task, info, refs["train"], refs["held_out"])
