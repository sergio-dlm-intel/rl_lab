"""MimicGen demo scenes in MuJoCo with joint-PD actuators (ADR 0002)."""

import re
from pathlib import Path
from typing import NamedTuple

import h5py
import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

DATA_ROOT = Path.home() / "data"
DEMO_FILES = {"stack": DATA_ROOT / "mimicgen/source/stack.hdf5"}
CORE_D0_FILES = {
    "stack": DATA_ROOT / "mimicgen/core/stack_d0.hdf5",
    "square": DATA_ROOT / "mimicgen/core/square_d0.hdf5",
    "threading": DATA_ROOT / "mimicgen/core/threading_d0.hdf5",
    "three_piece_assembly": DATA_ROOT / "mimicgen/core/three_piece_assembly_d0.hdf5",
}
# robosuite 1.4.1 models/assets; the demo XMLs reference them by absolute paths from the recording machine.
ROBOSUITE_ASSETS = DATA_ROOT / "robosuite-1.4.1/robosuite/models/assets"

ARM_JOINTS = tuple(f"robot0_joint{i}" for i in range(1, 8))
FINGER_JOINTS = ("gripper0_finger_joint1", "gripper0_finger_joint2")
CONTROL_DT = 0.05
# Joint PD tuning default: kp = armature * w^2, kv = 2 * armature * w at w = 2 pi ARM_PD_HZ.
ARM_PD_HZ = 4.0
# robosuite's torque limits.
ARM_TORQUE = np.array([80.0, 80.0, 80.0, 80.0, 80.0, 12.0, 12.0])
GRIPPER_KP, GRIPPER_FORCE = 1000.0, 20.0


class RobotReference(NamedTuple):
    arm: np.ndarray  # (T, 7) joint positions
    gripper: np.ndarray  # (T,) per-finger opening, finger1 = +g, finger2 = -g


class SimStates(NamedTuple):
    """Full MuJoCo state (robot and objects) per frame, recorded in a demo or simulated."""

    qpos: np.ndarray  # (T, nq)
    qvel: np.ndarray  # (T, nv)


class TrackingError(NamedTuple):
    arm_deg: np.ndarray  # (T, 7) |joint position error|
    arm_vel_deg_s: np.ndarray  # (T, 7) |joint velocity error|
    gripper_mm: np.ndarray  # (T,) |per-finger opening error|


class ObjectPoseError(NamedTuple):
    pos_m: dict[str, np.ndarray]  # body -> (T,) position error in metres
    ori_rad: dict[str, np.ndarray]  # body -> (T,) orientation error in radians


class ObjectTrackingError(NamedTuple):
    obj_pos_m: dict[str, np.ndarray]  # body -> (T,) position error in metres
    obj_ori_rad: dict[str, np.ndarray]  # body -> (T,) orientation error in radians
    ee_pos_m: np.ndarray  # (T,) end-effector position error in metres


def demo_xml(demo_file: Path, demo: str) -> str:
    with h5py.File(demo_file, "r") as f:
        xml = f["data"][demo].attrs["model_file"]
    return re.sub(r'file="[^"]*/robosuite/models/assets/', f'file="{ROBOSUITE_ASSETS}/', xml)


def load_demo_model(demo_file: Path, demo: str) -> mujoco.MjModel:
    """Demo scene with robosuite's torque actuators replaced by 7 arm joint PDs and 1 mirrored gripper PD."""
    spec = mujoco.MjSpec.from_string(demo_xml(demo_file, demo))
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    # Gravity compensated as on the real Franka, so the PD gains can stay low.
    for body in spec.bodies:
        if body.name.startswith(("robot0_", "gripper0_")):
            body.gravcomp = 1.0
    omega = 2 * np.pi * ARM_PD_HZ
    for name, torque in zip(ARM_JOINTS, ARM_TORQUE):
        joint = spec.joint(name)
        kp, kv = joint.armature * omega**2, 2 * joint.armature * omega
        _add_pd(spec, name, mujoco.mjtTrn.mjTRN_JOINT, kp, kv, joint.range, torque)

    tendon = spec.add_tendon(name="gripper0_opening")
    tendon.wrap_joint(FINGER_JOINTS[0], 0.5)
    tendon.wrap_joint(FINGER_JOINTS[1], -0.5)
    eq_data = np.zeros(mujoco.mjNEQDATA)
    eq_data[1] = -1.0
    spec.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, name1=FINGER_JOINTS[1], name2=FINGER_JOINTS[0], data=eq_data)
    # Opening-space PD equivalent to robosuite's per-finger kp and force limit on two fingers.
    _add_pd(spec, "gripper0_opening", mujoco.mjtTrn.mjTRN_TENDON, 2 * GRIPPER_KP, 0.0, [0.0, 0.04], 2 * GRIPPER_FORCE)
    return spec.compile()


def _add_pd(spec, target, trntype, kp, kv, ctrlrange, force):
    actuator = spec.add_actuator(name=f"pd_{target}", target=target, trntype=trntype)
    actuator.gainprm[0] = kp
    actuator.biastype = mujoco.mjtBias.mjBIAS_AFFINE
    actuator.biasprm[:3] = [0.0, -kp, -kv]
    actuator.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
    actuator.ctrlrange = ctrlrange
    actuator.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
    actuator.forcerange = [-force, force]


def joint_qpos_ids(model: mujoco.MjModel, names) -> np.ndarray:
    return np.array([model.jnt_qposadr[model.joint(name).id] for name in names])


def demo_states(model: mujoco.MjModel, demo_file: Path, demo: str) -> SimStates:
    with h5py.File(demo_file, "r") as f:
        states = f["data"][demo]["states"][:]
    # robosuite flattens the state as [time, qpos, qvel].
    qpos, qvel = states[:, 1 : 1 + model.nq], states[:, 1 + model.nq :]
    assert qvel.shape[1] == model.nv, "demo state does not match the model"
    return SimStates(qpos, qvel)


def robot_reference(model: mujoco.MjModel, states: SimStates) -> RobotReference:
    fingers = states.qpos[:, joint_qpos_ids(model, FINGER_JOINTS)]
    return RobotReference(states.qpos[:, joint_qpos_ids(model, ARM_JOINTS)], (fingers[:, 0] - fingers[:, 1]) / 2)


def tracking_error(model: mujoco.MjModel, demo: SimStates, sim: SimStates) -> TrackingError:
    """Error of a replay (sim[t] after step t) against the demo frame it targeted, demo[t + 1]."""
    ref, achieved = robot_reference(model, demo), robot_reference(model, sim)
    arm_dofs = np.array([model.jnt_dofadr[model.joint(name).id] for name in ARM_JOINTS])
    return TrackingError(
        np.rad2deg(np.abs(achieved.arm - ref.arm[1:])),
        np.rad2deg(np.abs(sim.qvel[:, arm_dofs] - demo.qvel[1:, arm_dofs])),
        1e3 * np.abs(achieved.gripper - ref.gripper[1:]),
    )


EE_SITE = "gripper0_grip_site"


def _quat_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle (rad) between wxyz quaternions, shape (...,)."""
    return 2.0 * np.arccos(np.clip(np.abs(np.sum(a * b, axis=-1)), 0.0, 1.0))


def _site_positions(model: mujoco.MjModel, states: SimStates, site_id: int) -> np.ndarray:
    """Compute (T, 3) site positions from qpos via mj_forward (CPU)."""
    data = mujoco.MjData(model)
    T = len(states.qpos)
    pos = np.empty((T, 3))
    for t in range(T):
        data.qpos[:] = states.qpos[t]
        data.qvel[:] = states.qvel[t]
        mujoco.mj_forward(model, data)
        pos[t] = data.site_xpos[site_id].copy()
    return pos


def _free_joint_qposadr(model: mujoco.MjModel, body_name: str) -> int:
    body_id = model.body(body_name).id
    for i in range(model.njnt):
        if model.jnt_type[i] == 0 and model.jnt_bodyid[i] == body_id:
            return model.jnt_qposadr[i]
    raise ValueError(f"no free joint on body {body_name}")


def object_pose_error(
    model: mujoco.MjModel, demo: SimStates, sim: SimStates, movable: list[str],
) -> ObjectPoseError:
    """Object-pose error of sim[t] vs demo[t + 1] (cheap, from qpos only)."""
    pos, ori = {}, {}
    for name in movable:
        adr = _free_joint_qposadr(model, name)
        ref_pose = demo.qpos[1:, adr : adr + 7]
        sim_pose = sim.qpos[:, adr : adr + 7]
        pos[name] = np.linalg.norm(sim_pose[:, :3] - ref_pose[:, :3], axis=1)
        ori[name] = _quat_angle(sim_pose[:, 3:7], ref_pose[:, 3:7])
    return ObjectPoseError(pos, ori)


def object_tracking_error(
    model: mujoco.MjModel, demo: SimStates, sim: SimStates, movable: list[str],
) -> ObjectTrackingError:
    """Object-pose and EE-position error of sim[t] vs demo[t + 1] (same convention as tracking_error)."""
    ope = object_pose_error(model, demo, sim, movable)
    ee_id = model.site(EE_SITE).id
    ref_ee = _site_positions(model, demo, ee_id)[1:]
    sim_ee = _site_positions(model, sim, ee_id)
    ee_err = np.linalg.norm(sim_ee - ref_ee, axis=1)
    return ObjectTrackingError(ope.pos_m, ope.ori_rad, ee_err)


def replay_ctrl(ref: RobotReference) -> np.ndarray:
    """Joint-PD setpoints (T - 1, 8) that replay a Robot reference: step t targets frame t + 1."""
    return np.concatenate([ref.arm[1:], ref.gripper[1:, None]], axis=1)


def simulate(model: mujoco.MjModel, qpos0: np.ndarray, qvel0: np.ndarray, ctrl: np.ndarray) -> SimStates:
    """Run ctrl (T, nu), each held for CONTROL_DT, in MuJoCo Warp from (qpos0, qvel0); returns the T states after each."""
    data = mujoco.MjData(model)
    data.qpos[:], data.qvel[:] = qpos0, qvel0
    mujoco.mj_forward(model, data)
    m, d = mjw.put_model(model), mjw.put_data(model, data)
    substeps = round(CONTROL_DT / model.opt.timestep)
    qpos, qvel = np.empty((len(ctrl), model.nq)), np.empty((len(ctrl), model.nv))
    graph = None
    for t, u in enumerate(ctrl):
        wp.copy(d.ctrl, wp.array(u[None].astype(np.float32), dtype=float))
        if graph is not None:
            wp.capture_launch(graph)
        elif t == 0:
            # First control step runs eagerly so every kernel is loaded before graph capture.
            for _ in range(substeps):
                mjw.step(m, d)
        else:
            with wp.ScopedCapture() as capture:
                for _ in range(substeps):
                    mjw.step(m, d)
            graph = capture.graph
            wp.capture_launch(graph)
        qpos[t], qvel[t] = d.qpos.numpy()[0], d.qvel.numpy()[0]
    return SimStates(qpos, qvel)
