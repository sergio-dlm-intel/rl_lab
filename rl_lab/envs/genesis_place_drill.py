"""
Drill pick-and-place on a Franka Panda in Genesis: stage S1 of the drill plan in
docs/2026-10-06_superquadric-grasping-plan.md.

HANDAL obj_000024 (assets/handal/obj_000024, from scripts/prepare_handal_asset.py) rests on one of its side poses
at a random yaw and xy. The robot must pick it up, carry it to a target xy on the table at least MIN_GOAL_DIST
away, set it down there and let go. Robot, actions and contract: genesis_franka.py, with the S0 settings: 70 N
finger cap with step 2's gains scaled to it, torsional friction, and ~0 finger and table friction so the object's
mu sets every contact (Genesis takes the max of the pair).

Observation (OBS_DIM = 45 + N_TOKENS * TOKEN_DIM), positions in the robot base frame, quaternions wxyz:
  q_arm 0:7 | qd_arm 7:14 | gripper width 14 | tau_ext / torque limit 15:22 | tcp_pose 22:29 | goal 29:32 |
  obj_pose 32:39 | tcp_to_obj 39:42 | obj_to_goal 42:45 | Object tokens 45: (N_TOKENS x 18, rl_lab/superquadrics.py)
obj_pose is frame O's position and its rotation since reset. The tokens are SuperDec's decomposition at reset
(token cache, per resting pose and yaw bin), moved every step by the object's motion since reset. goal is the
target xy at frame O's resting height.

Success, held for SUCCESS_HOLD steps: frame O within GOAL_THRESH of the target in xy and at its resting height,
the object at rest and no finger contact, after the object was lifted and then set down while grasped (drops and
drags do not count). The arm may keep moving once it has let go (S1 v3: requiring it static held success at ~2%).
"""

from pathlib import Path

import numpy as np
import torch

import genesis as gs
from genesis.utils import geom as gu

from rl_lab import superquadrics
from rl_lab.envs.genesis_franka import FINGER_TARGET_RANGE, SPAWN_CENTER, GenesisFrankaEnv
from rl_lab.envs.handal_asset import load_asset
from rl_lab.geometry import quat_conj, quat_mul, yaw_quat
from rl_lab.rl.networks import TokenSpec

ASSET_DIR = Path(__file__).resolve().parents[2] / "assets" / "handal" / "obj_000024"
POSES = (0, 1)  # the two side poses (p = 0.37 each); top-down handle grasps fit the stroke
SPAWN_HALF_SIZE = 0.15
MIN_GOAL_DIST = 0.15
N_GOAL_CANDIDATES = 8
GOAL_THRESH = 0.03
REST_HEIGHT_TOL = 0.01
REST_LIN_VEL, REST_ANG_VEL = 0.02, 0.2
LIFT_CLEARANCE = 0.02
SET_DOWN_HEIGHT = 0.015
SUCCESS_HOLD = 5
MAX_EPISODE_STEPS = 150
DROP_HEIGHT = 0.0005

FINGER_FORCE = 70.0  # the real Franka Hand's continuous force; 20 N cannot hold 2 kg at mu 0.4 (S0)
LOW_FRICTION = 0.01
NOMINAL_MASS, NOMINAL_MU = 1.2, 0.8
COACD_THRESHOLD = 0.05
REACH_ALIGN_WEIGHT = 0.05  # m per unit of closing-axis misalignment, in the "grasp" reach distance

N_TOKENS = 16
STATE_DIM = 45
OBS_DIM = STATE_DIM + N_TOKENS * superquadrics.TOKEN_DIM
TOKEN_SPEC = TokenSpec(n_tokens=N_TOKENS, token_dim=superquadrics.TOKEN_DIM)


class FrankaPlaceDrillEnv(GenesisFrankaEnv):
    finger_kp, finger_kv, finger_force = FINGER_FORCE / 0.01, FINGER_FORCE / 0.2, FINGER_FORCE
    goal_thresh = GOAL_THRESH
    camera_pose = {"pos": (1.15, -0.6, 0.5), "lookat": (0.6, 0.0, 0.05), "fov": 40}

    def __init__(
        self,
        num_envs,
        ignore_terminations=False,
        max_episode_steps=MAX_EPISODE_STEPS,
        render_res=None,
        reach="surface",
        asset_dir=ASSET_DIR,
        poses=POSES,
    ):
        assert reach in ("surface", "grasp")
        self.reach = reach
        asset_dir = Path(asset_dir)
        self._mesh_path, asset = load_asset(asset_dir)
        token_cache = np.load(asset_dir / "tokens.npz")
        grasps = np.load(asset_dir / "grasps.npz")
        poses = list(poses)
        super().__init__(
            num_envs,
            OBS_DIM,
            max_episode_steps,
            ignore_terminations,
            render_res,
            rigid_options=gs.options.RigidOptions(
                batch_links_info=True,
                friction_cone=gs.friction_cone.elliptic,
                enable_torsional_friction=True,
            ),
        )

        dev = self.device
        self.robot.set_friction_ratio(
            torch.full((num_envs, 2), LOW_FRICTION, device=dev), [f.idx_local for f in self._fingers]
        )
        self.plane.set_friction_ratio(torch.full((num_envs, 1), LOW_FRICTION, device=dev), [0])
        self.object.set_mass(torch.full((num_envs,), NOMINAL_MASS, device=dev))
        self.object.set_friction_ratio(torch.full((num_envs, 1), NOMINAL_MU, device=dev), [0])
        com = torch.tensor(asset["com_O"], dtype=torch.float32, device=dev)
        self.object.set_links_COM(com.expand(num_envs, 1, 3).contiguous(), [0])

        f32 = dict(dtype=torch.float32, device=dev)
        rest_T = torch.tensor(np.array([asset["stable_poses"][k]["T"] for k in poses]), **f32)
        self._rest_R, self._rest_z = rest_T[:, :3, :3], rest_T[:, 2, 3]
        self._yaws = torch.tensor(token_cache["yaws"], **f32)
        self._token_cache = torch.tensor(token_cache["tokens"][poses], **f32)
        self._grasp_c = torch.tensor(grasps["center_O"][poses], **f32)
        self._grasp_d = torch.tensor(grasps["closing_dir_O"][poses], **f32)
        self.best_grasp = {
            "center_O": torch.tensor([asset["stable_poses"][k]["grasp"]["center_O"] for k in poses], **f32),
            "closing_dir_O": torch.tensor([asset["stable_poses"][k]["grasp"]["closing_dir_O"] for k in poses], **f32),
        }

        B = num_envs
        self.pose_idx = torch.zeros(B, dtype=torch.long, device=dev)
        self.q_reset = torch.zeros(B, 4, **f32)
        self.tokens_O = torch.zeros(B, N_TOKENS, superquadrics.TOKEN_DIM, **f32)
        self.lifted_once = torch.zeros(B, dtype=torch.bool, device=dev)
        self.set_down = torch.zeros(B, dtype=torch.bool, device=dev)
        self.success_count = torch.zeros(B, dtype=torch.int32, device=dev)

    def _add_object(self):
        return self.scene.add_entity(
            gs.morphs.Mesh(
                file=str(self._mesh_path),
                pos=(*SPAWN_CENTER, 0.3),
                align=False,
                decompose_object_error_threshold=0.0,
                coacd_options=gs.options.CoacdOptions(threshold=COACD_THRESHOLD),
            ),
            material=gs.materials.Rigid(rho=1000.0, friction=1.0),
        )

    # ------------------------------------------------------------------ episode init

    def _sample_episode(self, env_idx):
        """One fixed-size draw for every env per reset event, so the RNG stream does not depend on who resets."""
        B, dev = self.num_envs, self.device
        u = torch.rand(B, 4 + 2 * N_GOAL_CANDIDATES, generator=self._rng, device=dev)[env_idx]
        noise = torch.randn(B, 9, generator=self._rng, device=dev)[env_idx]
        center = torch.tensor(SPAWN_CENTER, device=dev)
        pose = (u[:, 0] * len(self._rest_z)).long().clamp(max=len(self._rest_z) - 1)
        yaw_bin = (u[:, 1] * len(self._yaws)).long().clamp(max=len(self._yaws) - 1)
        obj_xy = center + (2 * u[:, 2:4] - 1) * SPAWN_HALF_SIZE
        # the first candidate far enough from the start, else the farthest one
        cand = center + (2 * u[:, 4:].view(-1, N_GOAL_CANDIDATES, 2) - 1) * SPAWN_HALF_SIZE
        dist = (cand - obj_xy[:, None]).norm(dim=-1)
        far = dist >= MIN_GOAL_DIST
        pick = torch.where(far.any(1), far.float().argmax(1), dist.argmax(1))
        goal_xy = cand[torch.arange(len(pick), device=dev), pick]
        return self._sample_qpos(noise), pose, yaw_bin, obj_xy, goal_xy

    def _reset_idx(self, env_idx):
        qpos, pose, yaw_bin, obj_xy, goal_xy = self._sample_episode(env_idx)
        quat = gu.R_to_quat(gu.quat_to_R(yaw_quat(self._yaws[yaw_bin])) @ self._rest_R[pose])
        rest_z = self._rest_z[pose]
        self._reset_robot(qpos, env_idx)
        self.object.set_pos(torch.cat([obj_xy, (rest_z + DROP_HEIGHT)[:, None]], 1), envs_idx=env_idx, zero_velocity=True)
        self.object.set_quat(quat, envs_idx=env_idx, zero_velocity=True)
        goal = torch.cat([goal_xy, rest_z[:, None]], 1)
        if self.goal_marker is not None:
            self.goal_marker.set_pos(goal * goal.new_tensor([1.0, 1.0, 0.0]), envs_idx=env_idx, zero_velocity=True)
        self.goal_pos[env_idx] = goal
        self.pose_idx[env_idx] = pose
        self.q_reset[env_idx] = quat
        self.tokens_O[env_idx] = self._token_cache[pose, yaw_bin]
        self.lifted_once[env_idx] = False
        self.set_down[env_idx] = False
        self.success_count[env_idx] = 0

    # ------------------------------------------------------------------ state

    def object_rel_quat(self):
        """Rotation since reset, q_now = q_rel * q_reset."""
        return quat_mul(self.object.get_quat(), quat_conj(self.q_reset))

    def world_tokens(self):
        """The reset decomposition moved by the object's motion since reset: R_i = R_rel R_i^O, t_i = R_rel t_i^O + p."""
        return superquadrics.transform(self.tokens_O, gu.quat_to_R(self.object_rel_quat()), self.object.get_pos())

    def _reach_distance(self, tcp_pos, tcp_quat):
        if self.reach == "surface":
            return superquadrics.surface_distance(tcp_pos, self.world_tokens())
        R = gu.quat_to_R(self.object.get_quat())
        c = (R[:, None] @ self._grasp_c[self.pose_idx][..., None])[..., 0] + self.object.get_pos()[:, None]
        d = (R[:, None] @ self._grasp_d[self.pose_idx][..., None])[..., 0]
        hand_y = gu.quat_to_R(tcp_quat)[:, None, :, 1]
        dist = (tcp_pos[:, None] - c).norm(dim=-1) + REACH_ALIGN_WEIGHT * (1 - (hand_y * d).sum(-1).abs())
        return dist.amin(1)

    def _evaluate(self, fresh=None, update=True):
        obj_pos = self.object.get_pos()
        d_xy = (self.goal_pos[:, :2] - obj_pos[:, :2]).norm(dim=1)
        height = obj_pos[:, 2] - self.goal_pos[:, 2]
        lin, ang = self.object.get_vel().norm(dim=1), self.object.get_ang().norm(dim=1)
        grasped, in_contact = self.finger_contacts()
        if fresh is not None:
            grasped[fresh] = False  # contacts are from before the reset
            in_contact[fresh] = False
        on_target = d_xy <= GOAL_THRESH
        at_rest = (height.abs() <= REST_HEIGHT_TOL) & (lin <= REST_LIN_VEL) & (ang <= REST_ANG_VEL)
        if update:
            self.lifted_once |= grasped & (height >= LIFT_CLEARANCE)
            self.set_down |= self.lifted_once & grasped & on_target & (height <= SET_DOWN_HEIGHT)
        placed = on_target & at_rest & self.set_down
        # the reward's placed branch: no velocity gate, so the settling wobble on release is not a reward cliff
        set_on_target = on_target & (height.abs() <= REST_HEIGHT_TOL) & self.set_down
        released = ~in_contact
        if update:
            ok = placed & released
            self.success_count.copy_(torch.where(ok, self.success_count + 1, torch.zeros_like(self.success_count)))
        return {
            "success": self.success_count >= SUCCESS_HOLD,
            "is_obj_placed": placed,
            "is_set_on_target": set_on_target,
            "is_released": released,
            "is_robot_static": self.is_robot_static(),
            "is_grasped": grasped,
            "lifted_once": self.lifted_once.clone(),
            "set_down": self.set_down.clone(),
            "dist_xy": d_xy,
            "height": height,
            "elapsed_steps": self.elapsed_steps.clone(),
        }

    def _observe(self):
        tcp_pos = self.tcp_pose()[0]
        obj_pos = self.object.get_pos()
        return torch.cat(
            [
                *self._proprio(),
                self.goal_pos,
                obj_pos,
                self.object_rel_quat(),
                obj_pos - tcp_pos,
                self.goal_pos - obj_pos,
                self.world_tokens().flatten(1),
            ],
            dim=1,
        )

    def _reward(self, info):
        """Staged: reach + grasp + carry (lifted) + lower (on target) <= 4; set down on target: 4 + opening (0.5)
        + released (1); success 6. Each step of letting go raises the reward."""
        tcp_pos, tcp_quat = self.tcp_pose()
        grasped = info["is_grasped"].float()
        d_xy, height = info["dist_xy"], info["height"]
        near = d_xy <= GOAL_THRESH
        reward = 1 - torch.tanh(5 * self._reach_distance(tcp_pos, tcp_quat))
        reward = reward + grasped
        lift_frac = (height / LIFT_CLEARANCE).clamp(0.0, 1.0)
        reward = reward + grasped * (1 - torch.tanh(5 * d_xy)) * torch.where(near, torch.ones_like(lift_frac), lift_frac)
        reward = reward + grasped * near.float() * (1 - torch.tanh(20 * height.clamp(min=0.0)))
        released = info["is_released"].float()
        opening = (self.robot.get_qpos()[:, 7:].sum(1) / (2 * FINGER_TARGET_RANGE[1])).clamp(0.0, 1.0)
        placed_reward = 4 + 0.5 * opening + released
        reward = torch.where(info["is_set_on_target"], placed_reward, reward)
        reward[info["success"]] = 6.0
        return reward / 6.0
