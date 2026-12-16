"""Batched Stack Tracking env in MuJoCo Warp on the VectorTaskEnv contract (#4)."""

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from rl_lab.envs.vector_env import VectorTaskEnv
from rl_lab.mimic import scene

OBS_DIM = 15  # q_arm 7 | qd_arm 7 | gripper_opening 1
ACT_DIM = 8
MAX_EPISODE_STEPS = 200
SIM_DT = 0.01  # 5 substeps per 20 Hz control step (tracking error unchanged vs robosuite's 0.002)
# MuJoCo Warp constraint buffer; Stack scene peaks at ~109 contacts at zero qpos.
NJMAX = 256


def _joint_dof_ids(model, names):
    return np.array([model.jnt_dofadr[model.joint(name).id] for name in names])


class StackTrackingEnv(VectorTaskEnv):
    """Stack scene in MuJoCo Warp with joint-PD actions (ADR 0002)."""

    def __init__(self, num_envs, demo_file=None, demo="demo_0", max_episode_steps=MAX_EPISODE_STEPS,
                 ignore_terminations=False, device=None):
        demo_file = demo_file or scene.DEMO_FILES["stack"]
        self._mjm = scene.load_demo_model(demo_file, demo)
        self._mjm.opt.timestep = SIM_DT
        self._states0 = scene.demo_states(self._mjm, demo_file, demo)
        self._arm_qpos_ids = scene.joint_qpos_ids(self._mjm, scene.ARM_JOINTS)
        self._arm_dof_ids = _joint_dof_ids(self._mjm, scene.ARM_JOINTS)
        self._finger_ids = scene.joint_qpos_ids(self._mjm, scene.FINGER_JOINTS)
        arm_lo = np.array([self._mjm.joint(name).range[0] for name in scene.ARM_JOINTS])
        arm_hi = np.array([self._mjm.joint(name).range[1] for name in scene.ARM_JOINTS])
        # Default pose: demo's first frame arm + closed gripper. action=0 maps here (ADR 0002).
        ref = scene.robot_reference(self._mjm, self._states0)
        self._default_ctrl = np.concatenate([ref.arm[0], [ref.gripper[0]]])
        self._ctrl_range = np.concatenate([arm_hi - arm_lo, [0.04]])
        if device is None:
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        super().__init__(num_envs, OBS_DIM, ACT_DIM, device, scene.CONTROL_DT, max_episode_steps, ignore_terminations)
        self._substeps = round(scene.CONTROL_DT / self._mjm.opt.timestep)
        self._init_sim(num_envs)

    def _init_sim(self, num_envs):
        data = mujoco.MjData(self._mjm)
        data.qpos[:] = self._states0.qpos[0]
        data.qvel[:] = self._states0.qvel[0]
        mujoco.mj_forward(self._mjm, data)
        self._m = mjw.put_model(self._mjm)
        self._d = mjw.put_data(self._mjm, data, nworld=num_envs, njmax=NJMAX)
        self._graph = None
        # Run one eager substep so every kernel compiles before CUDA graph capture.
        for _ in range(self._substeps):
            mjw.step(self._m, self._d)
        self._qpos_t = wp.to_torch(self._d.qpos)
        self._qvel_t = wp.to_torch(self._d.qvel)
        self._ctrl_t = wp.to_torch(self._d.ctrl)
        self._default_ctrl_t = torch.tensor(self._default_ctrl, dtype=torch.float32, device=self.device)
        self._ctrl_range_t = torch.tensor(self._ctrl_range, dtype=torch.float32, device=self.device)
        self._qpos0_t = torch.tensor(self._states0.qpos[0], dtype=torch.float32, device=self.device)
        self._qvel0_t = torch.tensor(self._states0.qvel[0], dtype=torch.float32, device=self.device)

    def _reset_idx(self, env_idx):
        self._qpos_t[env_idx] = self._qpos0_t
        self._qvel_t[env_idx] = self._qvel0_t

    def _apply_action(self, action):
        ctrl = self._default_ctrl_t + action * 0.5 * self._ctrl_range_t
        self._ctrl_t.copy_(ctrl)
        if self._graph is None:
            with wp.ScopedCapture() as capture:
                for _ in range(self._substeps):
                    mjw.step(self._m, self._d)
            self._graph = capture.graph
        wp.capture_launch(self._graph)

    def _observe(self):
        arm_q = self._qpos_t[:, self._arm_qpos_ids]
        arm_qd = self._qvel_t[:, self._arm_dof_ids]
        fingers = self._qpos_t[:, self._finger_ids]
        opening = (fingers[:, 0] - fingers[:, 1]).unsqueeze(1) / 2.0
        return torch.cat([arm_q, arm_qd, opening], dim=1)

    # Reward and success are deferred to the Tracking task ticket (#8).
    def _evaluate(self, fresh=None, update=True):
        return {"success": torch.zeros(self.num_envs, dtype=torch.bool, device=self.device),
                "elapsed_steps": self.elapsed_steps.clone()}

    def _reward(self, info):
        return torch.zeros(self.num_envs, device=self.device)

    def _sim_error(self):
        return ~torch.isfinite(self._qpos_t).all(dim=1)
