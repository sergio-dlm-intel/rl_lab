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
    """One demo's Robot reference plus the full simulator state per frame."""

    arm: np.ndarray  # (T, 7) joint positions
    gripper: np.ndarray  # (T,) per-finger opening, finger1 = +g, finger2 = -g
    qpos: np.ndarray  # (T, nq)
    qvel: np.ndarray  # (T, nv)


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
    data = np.zeros(mujoco.mjNEQDATA)
    data[1] = -1.0
    spec.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, name1=FINGER_JOINTS[1], name2=FINGER_JOINTS[0], data=data)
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


def robot_reference(model: mujoco.MjModel, demo_file: Path, demo: str) -> RobotReference:
    with h5py.File(demo_file, "r") as f:
        states = f["data"][demo]["states"][:]
    # robosuite flattens the state as [time, qpos, qvel].
    qpos, qvel = states[:, 1 : 1 + model.nq], states[:, 1 + model.nq :]
    assert qvel.shape[1] == model.nv, "demo state does not match the model"
    fingers = qpos[:, joint_qpos_ids(model, FINGER_JOINTS)]
    return RobotReference(qpos[:, joint_qpos_ids(model, ARM_JOINTS)], (fingers[:, 0] - fingers[:, 1]) / 2, qpos, qvel)


def replay_ctrl(ref: RobotReference) -> np.ndarray:
    """Joint-PD setpoints (T - 1, 8) that replay a Robot reference: step t targets frame t + 1."""
    return np.concatenate([ref.arm[1:], ref.gripper[1:, None]], axis=1)


def simulate(model: mujoco.MjModel, qpos0: np.ndarray, qvel0: np.ndarray, ctrl: np.ndarray) -> np.ndarray:
    """Run ctrl (T, nu), each held for CONTROL_DT, in MuJoCo Warp from (qpos0, qvel0); returns qpos (T, nq) after each."""
    data = mujoco.MjData(model)
    data.qpos[:], data.qvel[:] = qpos0, qvel0
    mujoco.mj_forward(model, data)
    m, d = mjw.put_model(model), mjw.put_data(model, data)
    substeps = round(CONTROL_DT / model.opt.timestep)
    qpos = np.empty((len(ctrl), model.nq))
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
        qpos[t] = d.qpos.numpy()[0]
    return qpos
