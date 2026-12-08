"""
PickCube on a Franka Panda in Genesis: step 2 of docs/2026-10-06_superquadric-grasping-plan.md.

A port of ManiSkill's PickCube-v1 with its Panda config (cube, goal, spawn regions, rest pose, reward, success) on
the shared Genesis Franka (genesis_franka.py: robot, actions, contract). Differences from ManiSkill, from the plan:
  * The cube spawns around the TCP's rest xy (0.615, 0), as it does in ManiSkill relative to the base.
  * ManiSkill's Panda gripper takes an absolute position; here it takes a delta (genesis_franka.py).
  * `is_grasped` is not observed (privileged); it still shapes the reward.
  * The observation adds the external joint torques (tau_ext) the real Franka reports.

Observation (OBS_DIM = 45), positions in the robot base frame, quaternions wxyz:
  q_arm 0:7 | qd_arm 7:14 | gripper width 14 | tau_ext / torque limit 15:22 | tcp_pose 22:29 |
  goal_pos 29:32 | obj_pose 32:39 | tcp_to_obj 39:42 | obj_to_goal 42:45
"""

import math

import torch

import genesis as gs

from rl_lab.envs.genesis_franka import SPAWN_CENTER, GenesisFrankaEnv
from rl_lab.geometry import yaw_quat

# ManiSkill PickCube-v1, Panda config
CUBE_HALF_SIZE = 0.02
GOAL_THRESH = 0.025
SPAWN_HALF_SIZE = 0.1
MAX_GOAL_HEIGHT = 0.3
MAX_EPISODE_STEPS = 50
CUBE_DENSITY = 1000.0

OBS_DIM = 45


class FrankaPickCubeEnv(GenesisFrankaEnv):
    goal_thresh = GOAL_THRESH

    def __init__(self, num_envs, ignore_terminations=False, max_episode_steps=MAX_EPISODE_STEPS, render_res=None):
        super().__init__(
            num_envs,
            OBS_DIM,
            max_episode_steps,
            ignore_terminations,
            render_res,
            # the default pyramidal cone drops ~78% of Franka grasps (genesis spike)
            rigid_options=gs.options.RigidOptions(friction_cone=gs.friction_cone.elliptic),
        )

    def _add_object(self):
        return self.scene.add_entity(
            gs.morphs.Box(size=(2 * CUBE_HALF_SIZE,) * 3, pos=(*SPAWN_CENTER, CUBE_HALF_SIZE)),
            material=gs.materials.Rigid(rho=CUBE_DENSITY),
            surface=gs.surfaces.Default(color=(1.0, 0.0, 0.0)),
        )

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
        cube_pos = torch.cat([cube_xy, torch.full_like(yaw[:, None], CUBE_HALF_SIZE)], 1)
        return self._sample_qpos(noise), cube_pos, yaw_quat(yaw), torch.cat([goal_xy, goal_z[:, None]], 1)

    def _reset_idx(self, env_idx):
        qpos, cube_pos, cube_quat, goal = self._sample_episode(env_idx)
        self._reset_robot(qpos, env_idx)
        self.object.set_pos(cube_pos, envs_idx=env_idx, zero_velocity=True)
        self.object.set_quat(cube_quat, envs_idx=env_idx, zero_velocity=True)
        if self.goal_marker is not None:
            self.goal_marker.set_pos(goal, envs_idx=env_idx, zero_velocity=True)
        self.goal_pos[env_idx] = goal

    def _evaluate(self, fresh=None, update=True):
        obj_pos = self.object.get_pos()
        is_obj_placed = (self.goal_pos - obj_pos).norm(dim=1) <= GOAL_THRESH
        is_robot_static = self.is_robot_static()
        is_grasped, _ = self.finger_contacts()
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
        tcp_pos = self.tcp_pose()[0]
        obj_pos, obj_quat = self.object.get_pos(), self.object.get_quat()
        return torch.cat(
            [*self._proprio(), self.goal_pos, obj_pos, obj_quat, obj_pos - tcp_pos, self.goal_pos - obj_pos], dim=1
        )

    def _reward(self, info):
        """ManiSkill PickCube compute_normalized_dense_reward."""
        obj_pos = self.object.get_pos()
        tcp_pos, _ = self.tcp_pose()
        grasped = info["is_grasped"].float()
        reward = 1 - torch.tanh(5 * (obj_pos - tcp_pos).norm(dim=1))
        reward = reward + grasped
        reward = reward + (1 - torch.tanh(5 * (self.goal_pos - obj_pos).norm(dim=1))) * grasped
        qd_arm = self.robot.get_dofs_velocity()[:, :7]
        reward = reward + (1 - torch.tanh(5 * qd_arm.norm(dim=1))) * info["is_obj_placed"].float()
        reward[info["success"]] = 5.0
        return reward / 5.0
