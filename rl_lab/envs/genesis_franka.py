"""
Franka Panda + Franka Hand in Genesis behind the VectorTaskEnv contract: the scene, the 8-D action, the TCP and the
finger contacts shared by the Genesis tasks (genesis_pick_cube.py, genesis_place_drill.py).

  * Robot base at the world origin, so world = robot base frame; gravity is compensated, as on the real robot.
  * Actions (8-D, in [-1, 1], 20 Hz): 7 arm joint deltas of up to ARM_DELTA added to the *current* joint positions,
    plus 1 finger delta of up to FINGER_DELTA added to the current half-width and applied to both fingers.
  * tau_ext: the external joint torques the real Franka reports (constraint forces on the arm joints).

Tasks subclass GenesisFrankaEnv, add their object in _add_object, and implement the remaining VectorTaskEnv hooks.
"""

import math
import os

# quadrants imports pip, after which setuptools' distutils shim breaks `import torch._dynamo`
os.environ.setdefault("QD_MANYLINUX2014_OK", "1")

import numpy as np
import torch

import genesis as gs
from genesis.utils.geom import quat_to_R, transform_by_quat
from genesis.utils.misc import qd_to_torch

from rl_lab.envs.vector_env import VectorTaskEnv

SPAWN_CENTER = (0.615, 0.0)  # the TCP's rest xy
REST_QPOS = (0.0, math.pi / 8, 0.0, -math.pi * 5 / 8, 0.0, math.pi * 3 / 4, math.pi / 4, 0.04, 0.04)
INIT_QPOS_NOISE = 0.02
STATIC_QVEL = 0.2
GRASP_MIN_FORCE = 0.5
GRASP_MAX_ANGLE_DEG = 85.0

# Control: 100 Hz physics, 20 Hz policy
SIM_DT = 0.01
CONTROL_DT = 0.05
ARM_DELTA = 0.1  # rad, ManiSkill's Panda pd_joint_delta_pos bound
FINGER_DELTA = 0.01  # m per finger
FINGER_TARGET_RANGE = (-0.01, 0.04)  # below the 0 limit, as ManiSkill, so thin objects still get squeezed
TCP_OFFSET = (0.0, 0.0, 0.1034)  # hand frame -> fingertip centre
ARM_TORQUE_LIMIT = (87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0)
ACT_DIM = 8


def ensure_genesis():
    if not gs._initialized:
        gs.init(backend=gs.gpu, precision="32", logging_level="warning")


class GenesisFrankaEnv(VectorTaskEnv):
    # finger PD: saturates at FINGER_FORCE 1 cm from its target and closes at FINGER_FORCE / kv m/s
    finger_kp, finger_kv, finger_force = 2000.0, 100.0, 20.0  # step 2's genesis spike: pure force control tunnels
    goal_thresh = 0.025  # radius of the rendered goal marker
    camera_pose = {"pos": (1.5, -1.0, 0.85), "lookat": (0.4, 0.0, 0.25), "fov": 45}

    def __init__(self, num_envs, obs_dim, max_episode_steps, ignore_terminations, render_res, rigid_options):
        ensure_genesis()
        super().__init__(num_envs, obs_dim, ACT_DIM, gs.device, CONTROL_DT, max_episode_steps, ignore_terminations)
        render = render_res is not None
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=SIM_DT, substeps=1),
            rigid_options=rigid_options,
            vis_options=gs.options.VisOptions(split_envs=True, shadow=False) if render else None,
            show_viewer=False,
        )
        self.plane = self.scene.add_entity(gs.morphs.Plane())
        self.robot = self.scene.add_entity(
            gs.morphs.MJCF(file="xml/franka_emika_panda/panda.xml"),
            material=gs.materials.Rigid(gravity_compensation=1.0),
        )
        self.object = self._add_object()
        self.goal_marker, self.camera = None, None
        if render:
            # visual only: no collision, and gravity-compensated so it floats where it is put
            self.goal_marker = self.scene.add_entity(
                gs.morphs.Sphere(radius=self.goal_thresh, collision=False),
                material=gs.materials.Rigid(gravity_compensation=1.0),
                surface=gs.surfaces.Default(color=(0.0, 1.0, 0.0, 0.5)),
            )
            self.camera = self.scene.add_camera(res=render_res, **self.camera_pose)
        self.scene.build(n_envs=num_envs)

        r = self.robot
        r.set_dofs_kp(np.full(2, self.finger_kp), [7, 8])
        r.set_dofs_kv(np.full(2, self.finger_kv), [7, 8])
        r.set_dofs_force_range(np.full(2, -self.finger_force), np.full(2, self.finger_force), [7, 8])
        lo, hi = r.get_dofs_limit()
        self._arm_lo, self._arm_hi = lo[:7].clone(), hi[:7].clone()
        self._arm_dofs = slice(r.dof_start, r.dof_start + 7)
        self._hand = r.get_link("hand")
        self._fingers = (r.get_link("left_finger"), r.get_link("right_finger"))

        dev = self.device
        self._rest_qpos = torch.tensor(REST_QPOS, device=dev)
        self._tcp_offset = torch.tensor(TCP_OFFSET, device=dev)
        self._tau_scale = 1.0 / torch.tensor(ARM_TORQUE_LIMIT, device=dev)
        self._cos_max_angle = math.cos(math.radians(GRASP_MAX_ANGLE_DEG))
        self.goal_pos = torch.zeros(num_envs, 3, device=dev)
        self.tau_ext = torch.zeros(num_envs, 7, device=dev)

    def _add_object(self):
        """Add the task's object entity to self.scene (before build) and return it."""
        raise NotImplementedError

    # ------------------------------------------------------------------ robot

    def _sample_qpos(self, noise):
        qpos = self._rest_qpos + INIT_QPOS_NOISE * noise
        qpos[:, 7:] = REST_QPOS[7]
        return qpos

    def _reset_robot(self, qpos, env_idx):
        self.robot.set_qpos(qpos, envs_idx=env_idx, zero_velocity=True)
        self.robot.control_dofs_position(qpos, envs_idx=env_idx)
        self.tau_ext[env_idx] = 0.0

    def _apply_action(self, action):
        q = self.robot.get_qpos()
        arm = torch.maximum(torch.minimum(q[:, :7] + ARM_DELTA * action[:, :7], self._arm_hi), self._arm_lo)
        half_width = (q[:, 7:].mean(1, keepdim=True) + FINGER_DELTA * action[:, 7:]).clamp(*FINGER_TARGET_RANGE)
        self.robot.control_dofs_position(torch.cat([arm, half_width, half_width], 1))
        for _ in range(round(CONTROL_DT / SIM_DT)):
            self.scene.step()
        qf_constraint = qd_to_torch(self.scene.rigid_solver.dyn_state.dofs.qf_constraint, transpose=True, copy=True)
        self.tau_ext.copy_(qf_constraint[:, self._arm_dofs])

    def _sim_error(self):
        return self.scene.rigid_solver.get_error_envs_mask()

    def tcp_pose(self):
        hand_pos, hand_quat = self._hand.get_pos(), self._hand.get_quat()
        return hand_pos + transform_by_quat(self._tcp_offset.expand_as(hand_pos), hand_quat), hand_quat

    def _proprio(self):
        """q_arm 7 | qd_arm 7 | gripper width 1 | tau_ext / torque limit 7 | tcp_pose 7, the common observation head."""
        q, qd = self.robot.get_qpos(), self.robot.get_dofs_velocity()
        tcp_pos, tcp_quat = self.tcp_pose()
        return [q[:, :7], qd[:, :7], q[:, 7:].sum(1, keepdim=True), self.tau_ext * self._tau_scale, tcp_pos, tcp_quat]

    def is_robot_static(self):
        return self.robot.get_dofs_velocity()[:, :7].abs().amax(1) <= STATIC_QVEL

    # ------------------------------------------------------------------ contacts

    def _finger_object_forces(self):
        """Contact force on each finger from the object, (B, 3) per finger, from pairwise contacts."""
        # Genesis 1.4.3's zero-copy contact path gathers with int32 indices, which torch < 2.6 rejects
        prev, gs.use_zerocopy = gs.use_zerocopy, False
        try:
            c = self.robot.get_contacts(with_entity=self.object)
        finally:
            gs.use_zerocopy = prev
        forces = []
        for link in self._fingers:
            on_a = (c["link_a"] == link.idx) & c["valid_mask"]
            on_b = (c["link_b"] == link.idx) & c["valid_mask"]
            forces.append((on_a[..., None] * c["force_a"] + on_b[..., None] * c["force_b"]).sum(1))
        return forces

    def finger_contacts(self):
        """
        (grasped, in_contact), each (B,) bool. grasped is ManiSkill's Panda.is_grasping: both fingers pushed open by
        the object with >= GRASP_MIN_FORCE within GRASP_MAX_ANGLE_DEG; in_contact: either finger touches it that hard.
        """
        grasped = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        in_contact = torch.zeros_like(grasped)
        for link, force in zip(self._fingers, self._finger_object_forces()):
            opening = quat_to_R(link.get_quat())[..., :, 1]  # finger joint axis, +q opens
            norm = force.norm(dim=-1)
            cos = (force * opening).sum(-1) / norm.clamp(min=1e-9)
            grasped &= (norm >= GRASP_MIN_FORCE) & (cos >= self._cos_max_angle)
            in_contact |= norm >= GRASP_MIN_FORCE
        return grasped, in_contact

    def render(self):
        """(B, H, W, 3) uint8 RGB of every env; needs render_res at construction."""
        rgb = self.camera.render(rgb=True)[0]
        rgb = rgb.cpu().numpy() if torch.is_tensor(rgb) else np.ascontiguousarray(rgb)
        return rgb.reshape(self.num_envs, *rgb.shape[-3:])
