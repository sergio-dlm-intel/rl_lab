"""
Drill pick-and-place on a Franka Panda in Genesis: stage S1 of the drill plan in
docs/2026-10-06_superquadric-grasping-plan.md.

HANDAL obj_000024 (assets/handal/obj_000024, from scripts/prepare_handal_asset.py) rests on one of its side poses
at a random yaw and xy. The robot must pick it up, carry it to a target xy on the table at least MIN_GOAL_DIST
away, set it down there and let go. Same contract, actions and control as FrankaPickCubeEnv (subclassed here),
with the S0 settings: 70 N finger cap with step 2's gains scaled to it, torsional friction, and ~0 finger and
table friction so the object's mu sets every contact (Genesis takes the max of the pair).

Observation (OBS_DIM = 45 + N_TOKENS * TOKEN_DIM), positions in the robot base frame, quaternions wxyz:
  q_arm 0:7 | qd_arm 7:14 | gripper width 14 | tau_ext / torque limit 15:22 | tcp_pose 22:29 | goal 29:32 |
  obj_pose 32:39 | tcp_to_obj 39:42 | obj_to_goal 42:45 | tokens 45: (slots x [scale 3, shape 2, R 9, t 3, exist 1])
obj_pose is frame O's position and its rotation since reset. The tokens are SuperDec's decomposition at reset
(token cache, per resting pose and yaw bin), moved every step by the object's motion since reset. goal is the
target xy at frame O's resting height.

Success, held for SUCCESS_HOLD steps: frame O within GOAL_THRESH of the target in xy and at its resting height,
the object at rest and no finger contact, after the object was lifted and then set down while grasped (drops and
drags do not count). The arm may keep moving once it has let go (S1 v3: requiring it static held success at ~2%).
"""

import math
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from envs.genesis_pick_cube import (
    ARM_TORQUE_LIMIT,
    CONTROL_DT,
    FINGER_TARGET_RANGE,
    GRASP_MAX_ANGLE_DEG,
    GRASP_MIN_FORCE,
    INIT_QPOS_NOISE,
    REST_QPOS,
    SIM_DT,
    SPAWN_CENTER,
    STATIC_QVEL,
    TCP_OFFSET,
    FrankaPickCubeEnv,
    ensure_genesis,
)
from envs.handal_asset import load_asset

import genesis as gs  # noqa: E402  (after envs.genesis_pick_cube, which sets up the environment)
from genesis.utils import geom as gu  # noqa: E402

ASSET_DIR = Path(__file__).resolve().parents[1] / "assets" / "handal" / "obj_000024"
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
FINGER_KP, FINGER_KV = FINGER_FORCE / 0.01, FINGER_FORCE / 0.2  # saturate 1 cm from target, close at 0.2 m/s
LOW_FRICTION = 0.01
NOMINAL_MASS, NOMINAL_MU = 1.2, 0.8
COACD_THRESHOLD = 0.05
REACH_ALIGN_WEIGHT = 0.05  # m per unit of closing-axis misalignment, in the "grasp" reach distance

N_TOKENS, TOKEN_DIM = 16, 18
STATE_DIM = 45
OBS_DIM = STATE_DIM + N_TOKENS * TOKEN_DIM
ACT_DIM = 8
TOKEN_SPEC = {"n_tokens": N_TOKENS, "token_dim": TOKEN_DIM}


def quat_mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        -1,
    )


def superquadric_radial_distance(p, scale, shape, R, t):
    """Radial distance of points p (B, 3) to each superquadric (B, P): x = R^T (p - t), (e1, e2) = shape."""
    x = torch.einsum("bpji,bpj->bpi", R, p[:, None] - t)
    lx = torch.log(x.abs().clamp_min(1e-9) / scale)
    e1, e2 = shape[..., 0], shape[..., 1]
    xy = torch.logaddexp(2 / e2 * lx[..., 0], 2 / e2 * lx[..., 1])
    log_f = torch.logaddexp(e2 / e1 * xy, 2 / e1 * lx[..., 2])
    return x.norm(dim=-1) * (1 - torch.exp(-e1 / 2 * log_f)).abs()


class FrankaPlaceDrillEnv(FrankaPickCubeEnv):
    """Batched Franka drill pick-and-place with ManiSkillVectorEnv(auto_reset=True, record_metrics=True) semantics."""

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
        ensure_genesis()
        assert reach in ("surface", "grasp")
        self.num_envs = num_envs
        self.ignore_terminations = ignore_terminations
        self.max_episode_steps = max_episode_steps
        self.control_timestep = CONTROL_DT
        self.reach = reach
        self.device = dev = gs.device
        self.single_observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        self.single_action_space = gym.spaces.Box(-1.0, 1.0, (ACT_DIM,), np.float32)
        self.observation_space = gym.vector.utils.batch_space(self.single_observation_space, num_envs)
        self.action_space = gym.vector.utils.batch_space(self.single_action_space, num_envs)

        asset_dir = Path(asset_dir)
        mesh_path, asset = load_asset(asset_dir)
        token_cache = np.load(asset_dir / "tokens.npz")
        grasps = np.load(asset_dir / "grasps.npz")
        poses = list(poses)

        render = render_res is not None
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=SIM_DT, substeps=1),
            rigid_options=gs.options.RigidOptions(
                batch_links_info=True,
                friction_cone=gs.friction_cone.elliptic,
                enable_torsional_friction=True,
            ),
            vis_options=gs.options.VisOptions(split_envs=True, shadow=False) if render else None,
            show_viewer=False,
        )
        self.plane = self.scene.add_entity(gs.morphs.Plane())
        self.robot = self.scene.add_entity(
            gs.morphs.MJCF(file="xml/franka_emika_panda/panda.xml"),
            material=gs.materials.Rigid(gravity_compensation=1.0),
        )
        self.drill = self.scene.add_entity(
            gs.morphs.Mesh(
                file=str(mesh_path),
                pos=(*SPAWN_CENTER, 0.3),
                align=False,
                decompose_object_error_threshold=0.0,
                coacd_options=gs.options.CoacdOptions(threshold=COACD_THRESHOLD),
            ),
            material=gs.materials.Rigid(rho=1000.0, friction=1.0),
        )
        self.goal_marker, self.camera = None, None
        if render:
            self.goal_marker = self.scene.add_entity(
                gs.morphs.Sphere(radius=GOAL_THRESH, collision=False),
                material=gs.materials.Rigid(gravity_compensation=1.0),
                surface=gs.surfaces.Default(color=(0.0, 1.0, 0.0, 0.5)),
            )
            self.camera = self.scene.add_camera(res=render_res, pos=(1.15, -0.6, 0.5), lookat=(0.6, 0.0, 0.05), fov=40)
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
        r.set_friction_ratio(torch.full((num_envs, 2), LOW_FRICTION, device=dev), [f.idx_local for f in self._fingers])
        self.plane.set_friction_ratio(torch.full((num_envs, 1), LOW_FRICTION, device=dev), [0])
        self.drill.set_mass(torch.full((num_envs,), NOMINAL_MASS, device=dev))
        self.drill.set_friction_ratio(torch.full((num_envs, 1), NOMINAL_MU, device=dev), [0])
        com = torch.tensor(asset["com_O"], dtype=torch.float32, device=dev)
        self.drill.set_links_COM(com.expand(num_envs, 1, 3).contiguous(), [0])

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

        self._rest_qpos = torch.tensor(REST_QPOS, device=dev)
        self._tcp_offset = torch.tensor(TCP_OFFSET, device=dev)
        self._tau_scale = 1.0 / torch.tensor(ARM_TORQUE_LIMIT, device=dev)
        self._cos_max_angle = math.cos(math.radians(GRASP_MAX_ANGLE_DEG))
        self._all = torch.arange(num_envs, device=dev)
        self._rng = torch.Generator(device=dev)
        self._rng.manual_seed(0)
        B = num_envs
        self.goal_pos = torch.zeros(B, 3, **f32)
        self.tau_ext = torch.zeros(B, 7, **f32)
        self.pose_idx = torch.zeros(B, dtype=torch.long, device=dev)
        self.q_reset = torch.zeros(B, 4, **f32)
        self.tokens_O = torch.zeros(B, N_TOKENS, TOKEN_DIM, **f32)
        self.lifted_once = torch.zeros(B, dtype=torch.bool, device=dev)
        self.set_down = torch.zeros(B, dtype=torch.bool, device=dev)
        self.success_count = torch.zeros(B, dtype=torch.int32, device=dev)
        self.elapsed_steps = torch.zeros(B, dtype=torch.int32, device=dev)
        self.returns = torch.zeros(B, **f32)
        self.success_once = torch.zeros(B, dtype=torch.bool, device=dev)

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
        qpos = self._rest_qpos + INIT_QPOS_NOISE * noise
        qpos[:, 7:] = REST_QPOS[7]
        return qpos, pose, yaw_bin, obj_xy, goal_xy

    def _reset_idx(self, env_idx):
        qpos, pose, yaw_bin, obj_xy, goal_xy = self._sample_episode(env_idx)
        yaw = self._yaws[yaw_bin]
        z = torch.zeros_like(yaw)
        yaw_q = torch.stack([torch.cos(yaw / 2), z, z, torch.sin(yaw / 2)], 1)
        quat = gu.R_to_quat(gu.quat_to_R(yaw_q) @ self._rest_R[pose])
        rest_z = self._rest_z[pose]
        self.robot.set_qpos(qpos, envs_idx=env_idx, zero_velocity=True)
        self.robot.control_dofs_position(qpos, envs_idx=env_idx)
        self.drill.set_pos(torch.cat([obj_xy, (rest_z + DROP_HEIGHT)[:, None]], 1), envs_idx=env_idx, zero_velocity=True)
        self.drill.set_quat(quat, envs_idx=env_idx, zero_velocity=True)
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
        self.tau_ext[env_idx] = 0.0
        self.elapsed_steps[env_idx] = 0
        self.returns[env_idx] = 0.0
        self.success_once[env_idx] = False

    # ------------------------------------------------------------------ state

    def _finger_cube_forces(self):
        """Contact force on each finger from the drill, (B, 3) per finger, from pairwise contacts."""
        prev, gs.use_zerocopy = gs.use_zerocopy, False
        try:
            c = self.robot.get_contacts(with_entity=self.drill)
        finally:
            gs.use_zerocopy = prev
        forces = []
        for link in self._fingers:
            on_a = (c["link_a"] == link.idx) & c["valid_mask"]
            on_b = (c["link_b"] == link.idx) & c["valid_mask"]
            forces.append((on_a[..., None] * c["force_a"] + on_b[..., None] * c["force_b"]).sum(1))
        return forces

    def object_rel_quat(self):
        """Rotation since reset, q_now = q_rel * q_reset."""
        # gu.transform_quat_by_quat gave run-to-run differences (~1e-8) on identical inputs
        return quat_mul(self.drill.get_quat(), self.q_reset * self.q_reset.new_tensor([1.0, -1.0, -1.0, -1.0]))

    def world_tokens(self):
        """The reset decomposition moved by the object's motion since reset: R_i = R_rel R_i^O, t_i = R_rel t_i^O + p."""
        R_rel = gu.quat_to_R(self.object_rel_quat())
        tok = self.tokens_O
        R = R_rel[:, None] @ tok[..., 5:14].unflatten(-1, (3, 3))
        t = (R_rel[:, None] @ tok[..., 14:17, None])[..., 0] + self.drill.get_pos()[:, None]
        return torch.cat([tok[..., :5], R.flatten(-2), t, tok[..., 17:]], -1)

    def _reach_distance(self, tcp_pos, tcp_quat):
        if self.reach == "surface":
            tok = self.world_tokens()
            d = superquadric_radial_distance(
                tcp_pos, tok[..., :3], tok[..., 3:5], tok[..., 5:14].unflatten(-1, (3, 3)), tok[..., 14:17]
            )
            return torch.where(tok[..., 17] > 0.5, d, torch.full_like(d, float("inf"))).amin(1)
        R = gu.quat_to_R(self.drill.get_quat())
        c = (R[:, None] @ self._grasp_c[self.pose_idx][..., None])[..., 0] + self.drill.get_pos()[:, None]
        d = (R[:, None] @ self._grasp_d[self.pose_idx][..., None])[..., 0]
        hand_y = gu.quat_to_R(tcp_quat)[:, None, :, 1]
        dist = (tcp_pos[:, None] - c).norm(dim=-1) + REACH_ALIGN_WEIGHT * (1 - (hand_y * d).sum(-1).abs())
        return dist.amin(1)

    def _evaluate(self, fresh=None, update=True):
        obj_pos = self.drill.get_pos()
        d_xy = (self.goal_pos[:, :2] - obj_pos[:, :2]).norm(dim=1)
        height = obj_pos[:, 2] - self.goal_pos[:, 2]
        lin, ang = self.drill.get_vel().norm(dim=1), self.drill.get_ang().norm(dim=1)
        grasped = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        in_contact = torch.zeros_like(grasped)
        for link, force in zip(self._fingers, self._finger_cube_forces()):
            opening = gu.quat_to_R(link.get_quat())[..., :, 1]
            norm = force.norm(dim=-1)
            cos = (force * opening).sum(-1) / norm.clamp(min=1e-9)
            grasped &= (norm >= GRASP_MIN_FORCE) & (cos >= self._cos_max_angle)
            in_contact |= norm >= GRASP_MIN_FORCE
        if fresh is not None:
            grasped[fresh] = False  # contacts are from before the reset
            in_contact[fresh] = False
        on_target = d_xy <= GOAL_THRESH
        at_rest = (height.abs() <= REST_HEIGHT_TOL) & (lin <= REST_LIN_VEL) & (ang <= REST_ANG_VEL)
        is_robot_static = self.robot.get_dofs_velocity()[:, :7].abs().amax(1) <= STATIC_QVEL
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
            "is_robot_static": is_robot_static,
            "is_grasped": grasped,
            "lifted_once": self.lifted_once.clone(),
            "set_down": self.set_down.clone(),
            "dist_xy": d_xy,
            "height": height,
            "elapsed_steps": self.elapsed_steps.clone(),
        }

    def _observe(self):
        q, qd = self.robot.get_qpos(), self.robot.get_dofs_velocity()
        tcp_pos, tcp_quat = self.tcp_pose()
        obj_pos = self.drill.get_pos()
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

    # ------------------------------------------------------------------ gym API

    def reset(self, *, seed=None, options=None):
        options = options or {}
        if seed is not None:
            self._rng.manual_seed(seed)
        env_idx = options.get("env_idx")
        env_idx = self._all if env_idx is None else torch.as_tensor(env_idx, device=self.device).flatten()
        self._reset_idx(env_idx)
        self._last_obs = self._observe()
        return self._last_obs, self._evaluate(fresh=env_idx, update=False)
