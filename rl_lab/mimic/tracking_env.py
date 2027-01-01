"""Batched Stack Tracking env in MuJoCo Warp on the VectorTaskEnv contract (#4, #8).

Implements the Tracking task from the spec (issue #8):
  - BeyondMimic exponential tracking reward
  - Termination on excessive object/EE error
  - Reference-based resets with return-based sampling
  - History observation with 3 fixed object slots
  - Sim context randomization
"""

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from rl_lab.envs.vector_env import VectorTaskEnv
from rl_lab.geometry import matrix_to_quat, quat_angle
from rl_lab.mimic import scene
from rl_lab.mimic.tracking_reward import (
    MAX_OBJ_SLOTS,
    check_termination,
    tracking_reward,
)

HISTORY_LEN = 10
GOAL_LEN = 10
ACT_DIM = 8  # 7 arm joints + 1 gripper opening
SIM_DT = 0.01
NJMAX = 256
MAX_EPISODE_STEPS = 200

# Observation layout (dict obs):
#   "proprio":  (HISTORY_LEN * (7 + 7 + 8 + 1),)   joint pos, joint vel, prev action, gripper opening
#   "objects":  (MAX_OBJ_SLOTS * 7,)                 current pose per slot (pos3 + quat4), padded
#   "goal":     (GOAL_LEN * (7 + 7 + MAX_OBJ_SLOTS * 7),)  next ref frames, relative to current
#   "obj_mask": (MAX_OBJ_SLOTS,)                     1.0 for real objects, 0.0 for padding
PROPRIO_PER_FRAME = 7 + 7 + ACT_DIM + 1  # arm_q, arm_qd, prev_action, opening
PROPRIO_DIM = HISTORY_LEN * PROPRIO_PER_FRAME
OBJ_DIM = MAX_OBJ_SLOTS * 7
GOAL_PER_FRAME = 7 + 7 + MAX_OBJ_SLOTS * 7  # arm_q, ee_pose(3+4), obj_poses
GOAL_DIM = GOAL_LEN * GOAL_PER_FRAME
MASK_DIM = MAX_OBJ_SLOTS

# Sim-context randomization (joint calibration offsets applied per env on reset).
JOINT_CAL_RANGE = 0.02  # rad
SIM_CONTEXT_DIM = 7  # joint calibration offsets

# Robosuite Stack task success: cubeA on cubeB.
STACK_XY_THRESH = 0.02  # m
STACK_Z_OFFSET = 0.045  # cubeB_half_z (0.025) + cubeA_half_z (0.02)
STACK_Z_TOL = 0.01      # m

# Noise magnitudes for observations.
JOINT_POS_NOISE = 0.005  # rad
JOINT_VEL_NOISE = 0.05   # rad/s
OBJ_POS_NOISE = 0.002    # m


def _joint_dof_ids(model, names):
    return np.array([model.jnt_dofadr[model.joint(name).id] for name in names])


def _mat_to_quat_np(R):
    """3x3 rotation matrix -> wxyz quaternion (numpy, single)."""
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, R.ravel())
    return q


class StackTrackingEnv(VectorTaskEnv):
    """Stack scene tracking task in MuJoCo Warp with reference-conditioned reward (#8)."""

    def __init__(self, num_envs, refs=None, ref_set=None,
                 max_episode_steps=MAX_EPISODE_STEPS,
                 ignore_terminations=False, device=None,
                 demo_file=None, demo="demo_0"):
        """
        Args:
            refs: list of Reference namedtuples for reset sampling.
                  If None, falls back to replaying a single demo.
            ref_set: a ReferenceSet (ignored if refs is given).
        """
        demo_file = demo_file or scene.DEMO_FILES["stack"]
        self._demo_file = demo_file
        self._mjm = scene.load_demo_model(demo_file, demo)
        self._mjm.opt.timestep = SIM_DT
        self._states0 = scene.demo_states(self._mjm, demo_file, demo)
        self._arm_qpos_ids = scene.joint_qpos_ids(self._mjm, scene.ARM_JOINTS)
        self._arm_dof_ids = _joint_dof_ids(self._mjm, scene.ARM_JOINTS)
        self._finger_ids = scene.joint_qpos_ids(self._mjm, scene.FINGER_JOINTS)
        self._ee_site_id = self._mjm.site(scene.EE_SITE).id

        arm_lo = np.array([self._mjm.joint(name).range[0] for name in scene.ARM_JOINTS])
        arm_hi = np.array([self._mjm.joint(name).range[1] for name in scene.ARM_JOINTS])
        ref = scene.robot_reference(self._mjm, self._states0)
        self._default_ctrl = np.concatenate([ref.arm[0], [ref.gripper[0]]])
        self._ctrl_range = np.concatenate([arm_hi - arm_lo, [0.04]])

        if device is None:
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        self._setup_refs(refs, ref_set)

        obs_dim = {
            "proprio": (PROPRIO_DIM,),
            "objects": (OBJ_DIM,),
            "goal": (GOAL_DIM,),
            "obj_mask": (MASK_DIM,),
            "sim_context": (SIM_CONTEXT_DIM,),
        }
        if self._shape_tokens is not None:
            from rl_lab.superquadrics import TOKEN_DIM
            shape_dim = MAX_OBJ_SLOTS * self._n_shape_tokens * TOKEN_DIM
            obs_dim["shape_context"] = (shape_dim,)
        super().__init__(num_envs, obs_dim, ACT_DIM, device, scene.CONTROL_DT, max_episode_steps, ignore_terminations)

        self._substeps = round(scene.CONTROL_DT / self._mjm.opt.timestep)
        self._init_sim(num_envs)
        self._init_tracking_state(num_envs, device)

    def _setup_refs(self, refs, ref_set):
        """Build the reference table and object-slot mapping."""
        self._shape_tokens = None
        if ref_set is not None and refs is None:
            refs = ref_set.train
            self._movable_names = list(ref_set.scene_info.movable)
            if ref_set.shapes is not None:
                from rl_lab.superquadrics import TOKEN_DIM
                self._n_shape_tokens = max(v.shape[0] for v in ref_set.shapes.values())
                shape = np.zeros((MAX_OBJ_SLOTS, self._n_shape_tokens, TOKEN_DIM))
                for j, name in enumerate(ref_set.scene_info.movable):
                    tok = ref_set.shapes[name]
                    shape[j, :tok.shape[0]] = tok
                self._shape_tokens = shape
        elif refs is not None:
            self._movable_names = list(refs[0].objects.keys())
        else:
            from rl_lab.mimic.references import Reference, object_reference
            obj_ref = object_reference(self._mjm, self._states0)
            self._movable_names = list(obj_ref.keys())
            robot = scene.robot_reference(self._mjm, self._states0)
            refs = [Reference("demo_0", robot, obj_ref)]

        self._refs = refs
        self._n_movable = len(self._movable_names)
        assert self._n_movable <= MAX_OBJ_SLOTS, f"too many movable objects: {self._n_movable}"

        self._obj_qpos_ids = []
        for name in self._movable_names:
            adr = scene._free_joint_qposadr(self._mjm, name)
            self._obj_qpos_ids.append(np.arange(adr, adr + 7))
        if self._obj_qpos_ids:
            self._obj_qpos_ids = np.stack(self._obj_qpos_ids)

        # Pre-compute reference data on CPU.
        self._ref_arm = []
        self._ref_gripper = []
        self._ref_obj = []
        self._ref_ee_pos = []
        self._ref_ee_quat = []
        self._ref_lengths = []

        for r in refs:
            T = len(r.robot.arm)
            self._ref_arm.append(r.robot.arm)
            self._ref_gripper.append(r.robot.gripper)
            obj_poses = np.zeros((T, self._n_movable, 7))
            for j, name in enumerate(self._movable_names):
                obj_poses[:, j] = r.objects[name]
            self._ref_obj.append(obj_poses)
            self._ref_lengths.append(T)

            demo_st = scene.demo_states(self._mjm, self._demo_file, r.demo)
            ee_pos = scene._site_positions(self._mjm, demo_st, self._ee_site_id)
            self._ref_ee_pos.append(ee_pos)

            data = mujoco.MjData(self._mjm)
            ee_quats = np.empty((T, 4))
            for t in range(T):
                data.qpos[:] = demo_st.qpos[t]
                data.qvel[:] = demo_st.qvel[t]
                mujoco.mj_forward(self._mjm, data)
                R = data.site_xmat[self._ee_site_id].reshape(3, 3)
                ee_quats[t] = _mat_to_quat_np(R)
            self._ref_ee_quat.append(ee_quats)

        self._arm_lo_np = np.array([self._mjm.joint(name).range[0] for name in scene.ARM_JOINTS])
        self._arm_hi_np = np.array([self._mjm.joint(name).range[1] for name in scene.ARM_JOINTS])

    def _init_sim(self, num_envs):
        data = mujoco.MjData(self._mjm)
        data.qpos[:] = self._states0.qpos[0]
        data.qvel[:] = self._states0.qvel[0]
        mujoco.mj_forward(self._mjm, data)
        self._m = mjw.put_model(self._mjm)
        self._d = mjw.put_data(self._mjm, data, nworld=num_envs, njmax=NJMAX)
        self._graph = None
        for _ in range(self._substeps):
            mjw.step(self._m, self._d)
        self._qpos_t = wp.to_torch(self._d.qpos)
        self._qvel_t = wp.to_torch(self._d.qvel)
        self._ctrl_t = wp.to_torch(self._d.ctrl)
        self._site_xpos_t = wp.to_torch(self._d.site_xpos)
        self._site_xmat_t = wp.to_torch(self._d.site_xmat)
        self._default_ctrl_t = torch.tensor(self._default_ctrl, dtype=torch.float32, device=self.device)
        self._ctrl_range_t = torch.tensor(self._ctrl_range, dtype=torch.float32, device=self.device)

    def _init_tracking_state(self, num_envs, device):
        self._joint_lo = torch.tensor(self._arm_lo_np, dtype=torch.float32, device=device)
        self._joint_hi = torch.tensor(self._arm_hi_np, dtype=torch.float32, device=device)
        self._obj_mask = torch.zeros(num_envs, MAX_OBJ_SLOTS, dtype=torch.bool, device=device)
        self._obj_mask[:, :self._n_movable] = True

        self._ref_idx = torch.zeros(num_envs, dtype=torch.long, device=device)
        self._ref_step = torch.zeros(num_envs, dtype=torch.long, device=device)
        self._ref_max_step = torch.zeros(num_envs, dtype=torch.long, device=device)

        self._history = torch.zeros(num_envs, HISTORY_LEN, PROPRIO_PER_FRAME, device=device)
        self._prev_action = torch.zeros(num_envs, ACT_DIM, device=device)
        self._prev_prev_action = torch.zeros(num_envs, ACT_DIM, device=device)

        # Sim context: per-env joint calibration offsets (added to arm ctrl setpoints).
        self._joint_cal_offset = torch.zeros(num_envs, 7, device=device)

        # Shape context: constant per episode, set on reset if shapes were provided.
        if self._shape_tokens is not None:
            from rl_lab.superquadrics import TOKEN_DIM
            shape_flat = torch.tensor(self._shape_tokens, dtype=torch.float32, device=device).flatten()
            self._shape_context_flat = shape_flat.unsqueeze(0).expand(num_envs, -1).contiguous()

        self._ref_returns = torch.zeros(len(self._refs), device=device)
        self._ref_counts = torch.zeros(len(self._refs), dtype=torch.long, device=device)

        # Padded cache for per-env reference trajectories.
        max_T = max(self._ref_lengths) + GOAL_LEN
        self._cache_len = max_T
        self._cur_ref_arm = torch.zeros(num_envs, max_T, 7, device=device)
        self._cur_ref_gripper = torch.zeros(num_envs, max_T, device=device)
        self._cur_ref_obj = torch.zeros(num_envs, max_T, self._n_movable, 7, device=device)
        self._cur_ref_ee_pos = torch.zeros(num_envs, max_T, 3, device=device)
        self._cur_ref_ee_quat = torch.zeros(num_envs, max_T, 4, device=device)

        self._terminated = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self._task_success_once = torch.zeros(num_envs, dtype=torch.bool, device=device)

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        # Inject task_success_once into episode dict for the eval harness.
        # info["final_info"] was captured before auto-reset, so its
        # "task_success_once" still has the pre-reset accumulated value.
        if "final_info" in info and "episode" in info["final_info"]:
            info["final_info"]["episode"]["task_success_once"] = info["final_info"]["task_success_once"]
        return obs, reward, terminated, truncated, info

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        env_idx = (options or {}).get("env_idx")
        if env_idx is None:
            self._task_success_once[:] = False
        else:
            idx = torch.as_tensor(env_idx, device=self.device).flatten()
            self._task_success_once[idx] = False
        return obs, info

    def _sample_ref(self, n: int) -> torch.Tensor:
        """Return-based reset sampling: lower-return references sampled more often."""
        if len(self._refs) == 1:
            return torch.zeros(n, dtype=torch.long, device=self.device)
        counts = self._ref_counts.float().clamp(min=1.0)
        avg_returns = self._ref_returns / counts
        weights = torch.softmax(-avg_returns, dim=0)
        return torch.multinomial(weights, n, replacement=True)

    def _load_ref_to_cache(self, env_idx: torch.Tensor, ref_indices: torch.Tensor):
        for env_i, ref_i in zip(env_idx.cpu().tolist(), ref_indices.cpu().tolist()):
            T = self._ref_lengths[ref_i]
            max_t = min(T, self._cache_len)
            self._cur_ref_arm[env_i, :max_t] = torch.as_tensor(self._ref_arm[ref_i][:max_t], dtype=torch.float32)
            self._cur_ref_gripper[env_i, :max_t] = torch.as_tensor(self._ref_gripper[ref_i][:max_t], dtype=torch.float32)
            self._cur_ref_obj[env_i, :max_t] = torch.as_tensor(self._ref_obj[ref_i][:max_t], dtype=torch.float32)
            self._cur_ref_ee_pos[env_i, :max_t] = torch.as_tensor(self._ref_ee_pos[ref_i][:max_t], dtype=torch.float32)
            self._cur_ref_ee_quat[env_i, :max_t] = torch.as_tensor(self._ref_ee_quat[ref_i][:max_t], dtype=torch.float32)
            if max_t < self._cache_len:
                self._cur_ref_arm[env_i, max_t:] = self._cur_ref_arm[env_i, max_t - 1]
                self._cur_ref_gripper[env_i, max_t:] = self._cur_ref_gripper[env_i, max_t - 1]
                self._cur_ref_obj[env_i, max_t:] = self._cur_ref_obj[env_i, max_t - 1]
                self._cur_ref_ee_pos[env_i, max_t:] = self._cur_ref_ee_pos[env_i, max_t - 1]
                self._cur_ref_ee_quat[env_i, max_t:] = self._cur_ref_ee_quat[env_i, max_t - 1]
            self._ref_max_step[env_i] = min(T - 1, self.max_episode_steps)
            self._ref_idx[env_i] = ref_i

    def _reset_idx(self, env_idx):
        n = len(env_idx)
        ref_indices = self._sample_ref(n)
        self._load_ref_to_cache(env_idx, ref_indices)

        for env_i, ref_i in zip(env_idx.cpu().tolist(), ref_indices.cpu().tolist()):
            demo_st = scene.demo_states(self._mjm, self._demo_file, self._refs[ref_i].demo)
            self._qpos_t[env_i] = torch.as_tensor(demo_st.qpos[0], dtype=torch.float32, device=self.device)
            self._qvel_t[env_i] = torch.as_tensor(demo_st.qvel[0], dtype=torch.float32, device=self.device)

        self._ref_step[env_idx] = 0
        self._history[env_idx] = 0.0
        self._prev_action[env_idx] = 0.0
        self._prev_prev_action[env_idx] = 0.0
        self._terminated[env_idx] = False
        # Randomize sim context: joint calibration offsets.
        self._joint_cal_offset[env_idx] = (2 * torch.rand(n, 7, generator=self._rng, device=self.device) - 1) * JOINT_CAL_RANGE
        # Update site data (EE pos/mat) from the new qpos without stepping physics.
        mjw.kinematics(self._m, self._d)

    def _apply_action(self, action):
        ctrl = self._default_ctrl_t + action * 0.5 * self._ctrl_range_t
        ctrl[:, :7] = ctrl[:, :7] + self._joint_cal_offset
        self._ctrl_t.copy_(ctrl)
        if self._graph is None:
            with wp.ScopedCapture() as capture:
                for _ in range(self._substeps):
                    mjw.step(self._m, self._d)
            self._graph = capture.graph
        wp.capture_launch(self._graph)
        self._prev_prev_action = self._prev_action
        self._prev_action = action.clone()

    def _get_arm_q(self):
        return self._qpos_t[:, self._arm_qpos_ids]

    def _get_arm_qd(self):
        return self._qvel_t[:, self._arm_dof_ids]

    def _get_gripper_opening(self):
        fingers = self._qpos_t[:, self._finger_ids]
        return (fingers[:, 0] - fingers[:, 1]) / 2.0

    def _get_obj_poses(self):
        if self._n_movable == 0:
            return torch.zeros(self.num_envs, 0, 7, device=self.device)
        ids = torch.tensor(self._obj_qpos_ids, dtype=torch.long, device=self.device)
        return self._qpos_t[:, ids]

    def _get_ee_pos(self):
        return self._site_xpos_t[:, self._ee_site_id]

    def _get_ee_quat(self):
        R = self._site_xmat_t[:, self._ee_site_id]
        return matrix_to_quat(R)

    def _observe(self):
        arm_q = self._get_arm_q()
        arm_qd = self._get_arm_qd()
        opening = self._get_gripper_opening().unsqueeze(1)

        arm_q_noisy = arm_q + JOINT_POS_NOISE * torch.randn_like(arm_q)
        arm_qd_noisy = arm_qd + JOINT_VEL_NOISE * torch.randn_like(arm_qd)

        frame = torch.cat([arm_q_noisy, arm_qd_noisy, self._prev_action, opening], dim=1)
        self._history = torch.roll(self._history, -1, dims=1)
        self._history[:, -1] = frame

        obj_poses = self._get_obj_poses()
        obj_padded = torch.zeros(self.num_envs, MAX_OBJ_SLOTS, 7, device=self.device)
        if self._n_movable > 0:
            obj_noisy = obj_poses.clone()
            obj_noisy[:, :, :3] = obj_noisy[:, :, :3] + OBJ_POS_NOISE * torch.randn_like(obj_noisy[:, :, :3])
            obj_padded[:, :self._n_movable] = obj_noisy

        t = self._ref_step
        arange = torch.arange(self.num_envs, device=self.device)
        cur_arm = arm_q
        cur_ee_pos = self._get_ee_pos()
        cur_obj = self._get_obj_poses() if self._n_movable > 0 else None

        goal_frames = []
        for offset in range(1, GOAL_LEN + 1):
            goal_t = (t + offset).clamp(max=self._cache_len - 1)
            ref_arm_t = self._cur_ref_arm[arange, goal_t]
            ref_ee_pos_t = self._cur_ref_ee_pos[arange, goal_t]
            ref_ee_quat_t = self._cur_ref_ee_quat[arange, goal_t]

            rel_arm = ref_arm_t - cur_arm
            rel_ee_pos = ref_ee_pos_t - cur_ee_pos

            rel_obj = torch.zeros(self.num_envs, MAX_OBJ_SLOTS, 7, device=self.device)
            if self._n_movable > 0:
                ref_obj_t = self._cur_ref_obj[arange, goal_t]
                rel_obj[:, :self._n_movable, :3] = ref_obj_t[:, :, :3] - cur_obj[:, :, :3]
                rel_obj[:, :self._n_movable, 3:7] = ref_obj_t[:, :, 3:7]

            goal_frame = torch.cat([rel_arm, rel_ee_pos, ref_ee_quat_t, rel_obj.flatten(1)], dim=1)
            goal_frames.append(goal_frame)

        obs = {
            "proprio": self._history.flatten(1),
            "objects": obj_padded.flatten(1),
            "goal": torch.cat(goal_frames, dim=1),
            "obj_mask": self._obj_mask.float(),
            "sim_context": self._joint_cal_offset,
        }
        if self._shape_tokens is not None:
            obs["shape_context"] = self._shape_context_flat
        return obs

    def _evaluate(self, fresh=None, update=True):
        if not update:
            return {
                "success": torch.zeros(self.num_envs, dtype=torch.bool, device=self.device),
                "task_success": torch.zeros(self.num_envs, dtype=torch.bool, device=self.device),
                "task_success_once": self._task_success_once.clone(),
                "elapsed_steps": self.elapsed_steps.clone(),
            }

        t = self._ref_step
        arange = torch.arange(self.num_envs, device=self.device)
        target_t = (t + 1).clamp(max=self._cache_len - 1)

        obj_poses = self._get_obj_poses()
        ref_obj = self._cur_ref_obj[arange, target_t]

        obj_pos_err = torch.zeros(self.num_envs, MAX_OBJ_SLOTS, device=self.device)
        obj_ori_err = torch.zeros(self.num_envs, MAX_OBJ_SLOTS, device=self.device)
        if self._n_movable > 0:
            obj_pos_err[:, :self._n_movable] = (obj_poses[:, :, :3] - ref_obj[:, :, :3]).norm(dim=2)
            obj_ori_err[:, :self._n_movable] = quat_angle(obj_poses[:, :, 3:7], ref_obj[:, :, 3:7])

        ee_pos = self._get_ee_pos()
        ref_ee_pos = self._cur_ref_ee_pos[arange, target_t]
        ee_pos_err = (ee_pos - ref_ee_pos).norm(dim=1)

        ee_quat = self._get_ee_quat()
        ref_ee_quat = self._cur_ref_ee_quat[arange, target_t]
        ee_ori_err = quat_angle(ee_quat, ref_ee_quat)

        arm_q = self._get_arm_q()
        ref_arm = self._cur_ref_arm[arange, target_t]
        joint_pos_err = (arm_q - ref_arm).abs().mean(dim=1)

        opening = self._get_gripper_opening()
        ref_gripper = self._cur_ref_gripper[arange, target_t]
        gripper_err = (opening - ref_gripper).abs()

        terminated = check_termination(obj_pos_err, obj_ori_err, self._obj_mask, ee_pos_err)
        if fresh is not None:
            terminated[fresh] = False
        self._terminated = terminated

        task_success = self._check_task_success()
        if fresh is not None:
            task_success[fresh] = False

        if update:
            self._task_success_once |= task_success
            self._ref_step = (t + 1).clamp(max=self._ref_max_step)

        return {
            "success": terminated,
            "task_success": task_success,
            "task_success_once": self._task_success_once.clone(),
            "elapsed_steps": self.elapsed_steps.clone(),
            "obj_pos_err": obj_pos_err,
            "obj_ori_err": obj_ori_err,
            "ee_pos_err": ee_pos_err,
            "ee_ori_err": ee_ori_err,
            "joint_pos_err": joint_pos_err,
            "gripper_err": gripper_err,
        }

    def _reward(self, info):
        if "obj_pos_err" not in info:
            return torch.zeros(self.num_envs, device=self.device)
        return tracking_reward(
            obj_pos_err=info["obj_pos_err"],
            obj_ori_err=info["obj_ori_err"],
            obj_mask=self._obj_mask,
            ee_pos_err=info["ee_pos_err"],
            ee_ori_err=info["ee_ori_err"],
            joint_pos_err=info["joint_pos_err"],
            gripper_err=info["gripper_err"],
            action=self._prev_action,
            prev_action=self._prev_prev_action,
            joint_pos=self._get_arm_q(),
            joint_lo=self._joint_lo,
            joint_hi=self._joint_hi,
        )

    def _check_task_success(self):
        """Robosuite Stack success: cubeA on top of cubeB."""
        if self._n_movable < 2:
            return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        obj_poses = self._get_obj_poses()  # (B, N_movable, 7)
        cubeA_pos = obj_poses[:, 0, :3]
        cubeB_pos = obj_poses[:, 1, :3]
        xy_ok = (cubeA_pos[:, :2] - cubeB_pos[:, :2]).norm(dim=1) < STACK_XY_THRESH
        z_target = cubeB_pos[:, 2] + STACK_Z_OFFSET
        z_ok = (cubeA_pos[:, 2] - z_target).abs() < STACK_Z_TOL
        return xy_ok & z_ok

    def _sim_error(self):
        return ~torch.isfinite(self._qpos_t).all(dim=1)
