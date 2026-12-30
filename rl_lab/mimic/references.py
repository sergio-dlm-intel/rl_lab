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
    shapes: dict[str, np.ndarray] | None = None  # body_name -> (P, 18) Object tokens in Object frame
    shape_origins: dict[str, np.ndarray] | None = None  # body_name -> (3,) Object frame origin in body coords
    feasible: np.ndarray | None = None  # (len(train) + len(held_out),) bool mask


PARKED_THRESHOLD = 5.0  # metres; bodies beyond this are parked out of scene


def _free_joint_bodies(model: mujoco.MjModel) -> list[tuple[str, str, int]]:
    """Return (joint_name, body_name, qposadr) for every free joint."""
    result = []
    for i in range(model.njnt):
        if model.jnt_type[i] == 0:
            body = model.body(model.jnt_bodyid[i]).name
            result.append((model.joint(i).name, body, model.jnt_qposadr[i]))
    return result


def _is_parked(pos: np.ndarray) -> bool:
    return bool(np.any(np.abs(pos) > PARKED_THRESHOLD))


def object_reference(model: mujoco.MjModel, states: scene.SimStates) -> dict[str, np.ndarray]:
    """Extract (T, 7) pose [pos3, wxyz_quat] for each free-joint body, excluding parked."""
    refs = {}
    for _, body_name, qposadr in _free_joint_bodies(model):
        if _is_parked(states.qpos[0, qposadr : qposadr + 3]):
            continue
        refs[body_name] = states.qpos[:, qposadr : qposadr + 7].copy()
    return refs


def task_scene_info(model: mujoco.MjModel, demo_file: Path, n_check: int = 10) -> SceneInfo:
    """Classify free-joint bodies as Movable, Fixture, or parked by inspecting demos."""
    free = _free_joint_bodies(model)
    parked, candidates = [], []
    with h5py.File(demo_file, "r") as f:
        demos = sorted(f["data"].keys())[:n_check]
    first_states = scene.demo_states(model, demo_file, demos[0])
    for _, body_name, qposadr in free:
        if _is_parked(first_states.qpos[0, qposadr : qposadr + 3]):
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
            pos_change = np.linalg.norm(poses[-1, :3] - poses[0, :3])
            # Quaternion distance: 1 - |q1·q2| (0 = identical, 1 = opposite).
            quat_change = 1.0 - np.abs(np.sum(poses[-1, 3:7] * poses[0, 3:7]))
            if pos_change > 0.005 or quat_change > 0.01:
                moved = True
                break
        (movable if moved else fixture).append(body_name)

    return SceneInfo(movable, fixture, parked)


def build_references(task: str, demo_file: Path, with_shapes: bool = False) -> ReferenceSet:
    """Build the full reference set with a deterministic 900/100 split."""
    with h5py.File(demo_file, "r") as f:
        demo_names = sorted(f["data"].keys())
    model = scene.load_demo_model(demo_file, demo_names[0])
    info = task_scene_info(model, demo_file)

    refs = []
    for demo_name in demo_names:
        states = scene.demo_states(model, demo_file, demo_name)
        robot = scene.robot_reference(model, states)
        all_obj = object_reference(model, states)
        objects = {name: all_obj[name] for name in info.movable}
        refs.append(Reference(demo_name, robot, objects))

    rng = np.random.default_rng(seed=0)
    indices = rng.permutation(len(refs))
    split = len(refs) - 100
    train = [refs[i] for i in sorted(indices[:split])]
    held_out = [refs[i] for i in sorted(indices[split:])]

    shapes, shape_origins = None, None
    if with_shapes:
        from rl_lab.mimic.shapes import exact_shape_context
        all_bodies = info.movable + info.fixture
        shapes, shape_origins = {}, {}
        for name in all_bodies:
            bid = model.body(name).id
            ctx = exact_shape_context(model, bid)
            shapes[name] = ctx.tokens
            shape_origins[name] = ctx.frame_origin

    return ReferenceSet(task, info, train, held_out, shapes, shape_origins)


# Feasibility thresholds from the spec (issue #1, user story 18).
OBJ_POS_THRESHOLD_M = 0.05
OBJ_ORI_THRESHOLD_RAD = 0.8
EE_POS_THRESHOLD_M = 0.15


def _obj_errors(model, demo, sim, movable):
    """Cheap object-pose errors from qpos (no forward kinematics)."""
    pos, ori = {}, {}
    for name in movable:
        adr = scene._free_joint_qposadr(model, name)
        ref_pose = demo.qpos[1:, adr : adr + 7]
        sim_pose = sim.qpos[:, adr : adr + 7]
        pos[name] = np.linalg.norm(sim_pose[:, :3] - ref_pose[:, :3], axis=1)
        ori[name] = scene._quat_angle(sim_pose[:, 3:7], ref_pose[:, 3:7])
    return pos, ori


def check_feasibility(
    ref_set: ReferenceSet, demo_file: Path,
    on_ref: "callable | None" = None,
) -> np.ndarray:
    """Replay each Reference's Robot reference and flag infeasible ones (#7).

    ``on_ref(i, n, demo, reasons)`` is called after each Reference if provided.
    """
    all_refs = list(ref_set.train) + list(ref_set.held_out)
    model = scene.load_demo_model(demo_file, all_refs[0].demo)
    feasible = np.ones(len(all_refs), dtype=bool)
    for i, ref in enumerate(all_refs):
        ctrl = scene.replay_ctrl(ref.robot)
        states0 = scene.demo_states(model, demo_file, ref.demo)
        sim = scene.simulate(model, states0.qpos[0], states0.qvel[0], ctrl)
        obj_pos, obj_ori = _obj_errors(model, states0, sim, ref_set.scene_info.movable)
        reasons = []
        for name in ref_set.scene_info.movable:
            max_pos = float(obj_pos[name].max())
            max_ori = float(obj_ori[name].max())
            if max_pos > OBJ_POS_THRESHOLD_M:
                reasons.append(f"{name} pos {max_pos:.4f} m")
            if max_ori > OBJ_ORI_THRESHOLD_RAD:
                reasons.append(f"{name} ori {max_ori:.3f} rad")
        if reasons:
            feasible[i] = False
        if on_ref is not None:
            on_ref(i, len(all_refs), ref.demo, reasons)
    return feasible


def save_references(ref_set: ReferenceSet, path: Path) -> None:
    """Save a ReferenceSet to an HDF5 file."""
    import json
    with h5py.File(path, "w") as f:
        f.attrs["task"] = ref_set.task
        f.attrs["scene_info"] = json.dumps(ref_set.scene_info._asdict())
        for split_name, refs in [("train", ref_set.train), ("held_out", ref_set.held_out)]:
            g = f.create_group(split_name)
            for r in refs:
                dg = g.create_group(r.demo)
                dg.create_dataset("arm", data=r.robot.arm)
                dg.create_dataset("gripper", data=r.robot.gripper)
                for body, pose in r.objects.items():
                    dg.create_dataset(body, data=pose)
        if ref_set.shapes is not None:
            sg = f.create_group("shapes")
            for body, tokens in ref_set.shapes.items():
                sg.create_dataset(body, data=tokens)
        if ref_set.shape_origins is not None:
            og = f.create_group("shape_origins")
            for body, origin in ref_set.shape_origins.items():
                og.create_dataset(body, data=origin)
        if ref_set.feasible is not None:
            f.create_dataset("feasible", data=ref_set.feasible.astype(np.uint8))


def load_references(path: Path) -> ReferenceSet:
    """Load a ReferenceSet from an HDF5 file."""
    import json
    with h5py.File(path, "r") as f:
        task = f.attrs["task"]
        info = SceneInfo(**json.loads(f.attrs["scene_info"]))
        refs = {}
        for split_name in ("train", "held_out"):
            g = f[split_name]
            split_refs = []
            for demo_name in sorted(g.keys()):
                dg = g[demo_name]
                robot = scene.RobotReference(dg["arm"][:], dg["gripper"][:])
                objects = {body: dg[body][:] for body in info.movable}
                split_refs.append(Reference(demo_name, robot, objects))
            refs[split_name] = split_refs
        shapes = None
        if "shapes" in f:
            shapes = {body: f["shapes"][body][:] for body in f["shapes"]}
        shape_origins = None
        if "shape_origins" in f:
            shape_origins = {body: f["shape_origins"][body][:] for body in f["shape_origins"]}
        feasible = None
        if "feasible" in f:
            feasible = f["feasible"][:].astype(bool)
    return ReferenceSet(task, info, refs["train"], refs["held_out"], shapes, shape_origins, feasible)
