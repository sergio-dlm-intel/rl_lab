"""
PickCube on a Franka Panda in Genesis: step 2 of docs/2026-10-06_superquadric-grasping-plan.md.

A port of ManiSkill's PickCube-v1 with its Panda config (cube, goal, spawn regions, rest pose, reward,
success) behind the ManiSkillVectorEnv contract, so PPOAgent, the training loop and the frozen
rl/evaluation.py run unchanged:
  reset(seed=, options=) -> (obs, info); options={"env_idx": idx} resets those envs,
      options={"reconfigure": True} is a full reset (Genesis needs no rebuild to be reproducible).
  step(action) -> (obs, reward, terminated, truncated, info), same-step auto-reset, with
      info["final_observation"], info["final_info"], and info["episode"] = return / episode_len /
      success_once (record_metrics=True semantics).

Differences from ManiSkill's PickCube-v1 + Panda, all from the plan:
  * Robot base at the world origin, so world = robot base frame; the cube spawns around the TCP's
    rest xy (0.615, 0), as it does in ManiSkill relative to the base.
  * Actions (8-D, in [-1, 1], 20 Hz): 7 arm joint deltas of up to ARM_DELTA added to the *current*
    joint positions, plus 1 finger delta of up to FINGER_DELTA added to the current half-width and
    applied to both fingers. ManiSkill's Panda gripper takes an absolute position instead.
  * `is_grasped` is not observed (privileged); it still shapes the reward.
  * The observation adds the external joint torques (tau_ext) the real Franka reports.

Observation (OBS_DIM = 45), positions in the robot base frame, quaternions wxyz:
  q_arm 0:7 | qd_arm 7:14 | gripper width 14 | tau_ext / torque limit 15:22 | tcp_pose 22:29 |
  goal_pos 29:32 | obj_pose 32:39 | tcp_to_obj 39:42 | obj_to_goal 42:45
"""

import math
import os

# quadrants imports pip, after which setuptools' distutils shim breaks `import torch._dynamo`
os.environ.setdefault("QD_MANYLINUX2014_OK", "1")

import gymnasium as gym
import numpy as np
import torch

import genesis as gs
from genesis.utils.geom import quat_to_R, transform_by_quat
from genesis.utils.misc import qd_to_torch

# ManiSkill PickCube-v1, Panda config
CUBE_HALF_SIZE = 0.02
GOAL_THRESH = 0.025
SPAWN_CENTER = (0.615, 0.0)
SPAWN_HALF_SIZE = 0.1
MAX_GOAL_HEIGHT = 0.3
REST_QPOS = (0.0, math.pi / 8, 0.0, -math.pi * 5 / 8, 0.0, math.pi * 3 / 4, math.pi / 4, 0.04, 0.04)
INIT_QPOS_NOISE = 0.02
MAX_EPISODE_STEPS = 50
STATIC_QVEL = 0.2
GRASP_MIN_FORCE = 0.5
GRASP_MAX_ANGLE_DEG = 85.0
CUBE_DENSITY = 1000.0

# Control: 100 Hz physics, 20 Hz policy
SIM_DT = 0.01
CONTROL_DT = 0.05
ARM_DELTA = 0.1  # rad, ManiSkill's Panda pd_joint_delta_pos bound
FINGER_DELTA = 0.01  # m per finger; the finger PD's force cap (kp * 0.01 = 20 N) and speed (20 N / kv = 0.2 m/s)
FINGER_TARGET_RANGE = (-0.01, 0.04)  # below the 0 limit, as ManiSkill, so thin objects still get squeezed
FINGER_KP, FINGER_KV, FINGER_FORCE = 2000.0, 100.0, 20.0  # genesis spike: pure force control tunnels
TCP_OFFSET = (0.0, 0.0, 0.1034)  # hand frame -> fingertip centre
ARM_TORQUE_LIMIT = (87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0)

OBS_DIM = 45
ACT_DIM = 8
OBS_LIMIT = 1e3  # no healthy observation comes near this (positions < 2 m, normalised torques ~1)


def ensure_genesis():
    if not gs._initialized:
        gs.init(backend=gs.gpu, precision="32", logging_level="warning")


class FrankaPickCubeEnv:
    """Batched Franka PickCube with ManiSkillVectorEnv(auto_reset=True, record_metrics=True) semantics."""

    def __init__(self, num_envs, ignore_terminations=False, max_episode_steps=MAX_EPISODE_STEPS, render_res=None):
        ensure_genesis()
        self.num_envs = num_envs
        self.ignore_terminations = ignore_terminations
        self.max_episode_steps = max_episode_steps
        self.control_timestep = CONTROL_DT
        self.device = gs.device
        self.single_observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        self.single_action_space = gym.spaces.Box(-1.0, 1.0, (ACT_DIM,), np.float32)
        self.observation_space = gym.vector.utils.batch_space(self.single_observation_space, num_envs)
        self.action_space = gym.vector.utils.batch_space(self.single_action_space, num_envs)

        render = render_res is not None
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=SIM_DT, substeps=1),
            # the default pyramidal cone drops ~78% of Franka grasps (genesis spike)
            rigid_options=gs.options.RigidOptions(friction_cone=gs.friction_cone.elliptic),
            vis_options=gs.options.VisOptions(split_envs=True, shadow=False) if render else None,
            show_viewer=False,
        )
        self.scene.add_entity(gs.morphs.Plane())
        # gravity is compensated, as on the real robot and in ManiSkill
        self.robot = self.scene.add_entity(
            gs.morphs.MJCF(file="xml/franka_emika_panda/panda.xml"),
            material=gs.materials.Rigid(gravity_compensation=1.0),
        )
        self.cube = self.scene.add_entity(
            gs.morphs.Box(size=(2 * CUBE_HALF_SIZE,) * 3, pos=(*SPAWN_CENTER, CUBE_HALF_SIZE)),
            material=gs.materials.Rigid(rho=CUBE_DENSITY),
            surface=gs.surfaces.Default(color=(1.0, 0.0, 0.0)),
        )
        self.goal_marker, self.camera = None, None
        if render:
            # visual only: no collision, and gravity-compensated so it floats where it is put
            self.goal_marker = self.scene.add_entity(
                gs.morphs.Sphere(radius=GOAL_THRESH, collision=False),
                material=gs.materials.Rigid(gravity_compensation=1.0),
                surface=gs.surfaces.Default(color=(0.0, 1.0, 0.0, 0.5)),
            )
            self.camera = self.scene.add_camera(
                res=render_res, pos=(1.5, -1.0, 0.85), lookat=(0.4, 0.0, 0.25), fov=45
            )
        self.scene.build(n_envs=num_envs)

        r = self.robot
        r.set_dofs_kp(np.full(2, FINGER_KP), [7, 8])
        r.set_dofs_kv(np.full(2, FINGER_KV), [7, 8])
        r.set_dofs_force_range(np.full(2, -FINGER_FORCE), np.full(2, FINGER_FORCE), [7, 8])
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
        self._all = torch.arange(num_envs, device=dev)
        self._rng = torch.Generator(device=dev)
        self._rng.manual_seed(0)
        self.goal_pos = torch.zeros(num_envs, 3, device=dev)
        self.tau_ext = torch.zeros(num_envs, 7, device=dev)
        self.elapsed_steps = torch.zeros(num_envs, dtype=torch.int32, device=dev)
        self.returns = torch.zeros(num_envs, device=dev)
        self.success_once = torch.zeros(num_envs, dtype=torch.bool, device=dev)

    # ------------------------------------------------------------------ episode init

    def _sample_episode(self, env_idx):
        """One fixed-size draw for every env per reset event, so the RNG stream does not depend on who resets."""
        B, dev = self.num_envs, self.device
        u = torch.rand(B, 6, generator=self._rng, device=dev)[env_idx]
        noise = torch.randn(B, 9, generator=self._rng, device=dev)[env_idx]
        center = torch.tensor(SPAWN_CENTER, device=dev)
        cube_xy = center + (2 * u[:, 0:2] - 1) * SPAWN_HALF_SIZE
        yaw = 2 * math.pi * u[:, 2]
        goal_xy = center + (2 * u[:, 3:5] - 1) * SPAWN_HALF_SIZE
        goal_z = u[:, 5] * MAX_GOAL_HEIGHT + CUBE_HALF_SIZE
        qpos = self._rest_qpos + INIT_QPOS_NOISE * noise
        qpos[:, 7:] = REST_QPOS[7]
        cube_pos = torch.cat([cube_xy, torch.full_like(yaw[:, None], CUBE_HALF_SIZE)], 1)
        zeros = torch.zeros_like(yaw)
        cube_quat = torch.stack([torch.cos(yaw / 2), zeros, zeros, torch.sin(yaw / 2)], 1)
        return qpos, cube_pos, cube_quat, torch.cat([goal_xy, goal_z[:, None]], 1)

    def _reset_idx(self, env_idx):
        qpos, cube_pos, cube_quat, goal = self._sample_episode(env_idx)
        self.robot.set_qpos(qpos, envs_idx=env_idx, zero_velocity=True)
        self.robot.control_dofs_position(qpos, envs_idx=env_idx)
        self.cube.set_pos(cube_pos, envs_idx=env_idx, zero_velocity=True)
        self.cube.set_quat(cube_quat, envs_idx=env_idx, zero_velocity=True)
        if self.goal_marker is not None:
            self.goal_marker.set_pos(goal, envs_idx=env_idx, zero_velocity=True)
        self.goal_pos[env_idx] = goal
        self.tau_ext[env_idx] = 0.0
        self.elapsed_steps[env_idx] = 0
        self.returns[env_idx] = 0.0
        self.success_once[env_idx] = False

    # ------------------------------------------------------------------ state

    def tcp_pose(self):
        hand_pos, hand_quat = self._hand.get_pos(), self._hand.get_quat()
        return hand_pos + transform_by_quat(self._tcp_offset.expand_as(hand_pos), hand_quat), hand_quat

    def _finger_cube_forces(self):
        """Contact force on each finger from the cube, (B, 3) per finger, from pairwise contacts."""
        # Genesis 1.4.3's zero-copy contact path gathers with int32 indices, which torch < 2.6 rejects
        prev, gs.use_zerocopy = gs.use_zerocopy, False
        try:
            c = self.robot.get_contacts(with_entity=self.cube)
        finally:
            gs.use_zerocopy = prev
        forces = []
        for link in self._fingers:
            on_a = (c["link_a"] == link.idx) & c["valid_mask"]
            on_b = (c["link_b"] == link.idx) & c["valid_mask"]
            forces.append((on_a[..., None] * c["force_a"] + on_b[..., None] * c["force_b"]).sum(1))
        return forces

    def is_grasping(self):
        """ManiSkill's Panda.is_grasping: both fingers pushed open by the cube with >= 0.5 N within 85 degrees."""
        grasped = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        for link, force in zip(self._fingers, self._finger_cube_forces()):
            opening = quat_to_R(link.get_quat())[..., :, 1]  # finger joint axis, +q opens
            norm = force.norm(dim=-1)
            cos = (force * opening).sum(-1) / norm.clamp(min=1e-9)
            grasped &= (norm >= GRASP_MIN_FORCE) & (cos >= self._cos_max_angle)
        return grasped

    def _evaluate(self, fresh=None):
        obj_pos = self.cube.get_pos()
        is_obj_placed = (self.goal_pos - obj_pos).norm(dim=1) <= GOAL_THRESH
        is_robot_static = self.robot.get_dofs_velocity()[:, :7].abs().amax(1) <= STATIC_QVEL
        is_grasped = self.is_grasping()
        if fresh is not None:
            is_grasped[fresh] = False  # contacts are from before the reset
        return {
            "success": is_obj_placed & is_robot_static,
            "is_obj_placed": is_obj_placed,
            "is_robot_static": is_robot_static,
            "is_grasped": is_grasped,
            "elapsed_steps": self.elapsed_steps.clone(),
        }

    def _observe(self):
        q, qd = self.robot.get_qpos(), self.robot.get_dofs_velocity()
        tcp_pos, tcp_quat = self.tcp_pose()
        obj_pos, obj_quat = self.cube.get_pos(), self.cube.get_quat()
        return torch.cat(
            [
                q[:, :7],
                qd[:, :7],
                q[:, 7:].sum(1, keepdim=True),
                self.tau_ext * self._tau_scale,
                tcp_pos,
                tcp_quat,
                self.goal_pos,
                obj_pos,
                obj_quat,
                obj_pos - tcp_pos,
                self.goal_pos - obj_pos,
            ],
            dim=1,
        )

    def _reward(self, info):
        """ManiSkill PickCube compute_normalized_dense_reward."""
        obj_pos = self.cube.get_pos()
        tcp_pos, _ = self.tcp_pose()
        grasped = info["is_grasped"].float()
        reward = 1 - torch.tanh(5 * (obj_pos - tcp_pos).norm(dim=1))
        reward = reward + grasped
        reward = reward + (1 - torch.tanh(5 * (self.goal_pos - obj_pos).norm(dim=1))) * grasped
        qd_arm = self.robot.get_dofs_velocity()[:, :7]
        reward = reward + (1 - torch.tanh(5 * qd_arm.norm(dim=1))) * info["is_obj_placed"].float()
        reward[info["success"]] = 5.0
        return reward / 5.0

    # ------------------------------------------------------------------ gym API

    def reset(self, *, seed=None, options=None):
        options = options or {}
        if seed is not None:
            self._rng.manual_seed(seed)
        env_idx = options.get("env_idx")
        env_idx = self._all if env_idx is None else torch.as_tensor(env_idx, device=self.device).flatten()
        self._reset_idx(env_idx)
        self._last_obs = self._observe()
        return self._last_obs, self._evaluate(fresh=env_idx)

    def step(self, action):
        action = torch.as_tensor(action, dtype=torch.float32, device=self.device).clamp(-1.0, 1.0)
        q = self.robot.get_qpos()
        arm = torch.maximum(torch.minimum(q[:, :7] + ARM_DELTA * action[:, :7], self._arm_hi), self._arm_lo)
        half_width = (q[:, 7:].mean(1, keepdim=True) + FINGER_DELTA * action[:, 7:]).clamp(*FINGER_TARGET_RANGE)
        self.robot.control_dofs_position(torch.cat([arm, half_width, half_width], 1))
        for _ in range(round(CONTROL_DT / SIM_DT)):
            self.scene.step()
        qf_constraint = qd_to_torch(self.scene.rigid_solver.dyn_state.dofs.qf_constraint, transpose=True, copy=True)
        self.tau_ext.copy_(qf_constraint[:, self._arm_dofs])
        self.elapsed_steps += 1

        info = self._evaluate()
        obs = self._observe()
        reward = self._reward(info)
        # a diverged env (solver error, non-finite or exploding state) must not put NaNs into PPO's returns
        sim_error = (
            self.scene.rigid_solver.get_error_envs_mask()
            | ~torch.isfinite(obs).all(1)
            | (obs.abs().amax(1) > OBS_LIMIT)
            | ~torch.isfinite(reward)
        )
        if sim_error.any():
            obs = torch.where(sim_error[:, None], self._last_obs, obs)
            reward = torch.where(sim_error, torch.zeros_like(reward), reward)
        truncated = self.elapsed_steps >= self.max_episode_steps
        truncated |= sim_error
        terminated = torch.zeros_like(truncated) if self.ignore_terminations else info["success"].clone()

        self.returns += reward
        self.success_once |= info["success"]
        info["episode"] = {
            "success_once": self.success_once.clone(),
            "return": self.returns.clone(),
            "episode_len": self.elapsed_steps.clone(),
            "reward": self.returns / self.elapsed_steps,
        }
        if self.ignore_terminations:
            info["episode"]["success_at_end"] = info["success"].clone()
        info["sim_error"] = sim_error

        done = terminated | truncated
        if done.any():
            final_obs, final_info = obs.clone(), info
            obs, info = self.reset(options={"env_idx": self._all[done]})
            info["final_observation"] = final_obs
            info["final_info"] = final_info
            info["_final_info"] = done
            info["_final_observation"] = done
            info["_elapsed_steps"] = done
        self._last_obs = obs
        return obs, reward, terminated, truncated, info

    def render(self):
        """(B, H, W, 3) uint8 RGB of every env; needs render_res at construction."""
        return np.asarray(torch.as_tensor(self.camera.render(rgb=True)[0]).cpu())

    def close(self):
        pass
