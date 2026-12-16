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
NJMAX = 256


class StackTrackingEnv(VectorTaskEnv):
    """Stack scene in MuJoCo Warp with joint-PD actions (ADR 0002)."""

    def __init__(self, num_envs, demo_file=None, demo="demo_0", max_episode_steps=MAX_EPISODE_STEPS,
                 ignore_terminations=False, device=None):
        demo_file = demo_file or scene.DEMO_FILES["stack"]
        self._mjm = scene.load_demo_model(demo_file, demo)
        self._mjm.opt.timestep = SIM_DT
        self._states0 = scene.demo_states(self._mjm, demo_file, demo)
        self._arm_ids = scene.joint_qpos_ids(self._mjm, scene.ARM_JOINTS)
        self._finger_ids = scene.joint_qpos_ids(self._mjm, scene.FINGER_JOINTS)
        arm_lo = np.array([self._mjm.joint(name).range[0] for name in scene.ARM_JOINTS])
        arm_hi = np.array([self._mjm.joint(name).range[1] for name in scene.ARM_JOINTS])
        self._ctrl_lo = np.concatenate([arm_lo, [0.0]])
        self._ctrl_hi = np.concatenate([arm_hi, [0.04]])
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
        # Warm up: run one eager step so kernels compile before graph capture.
        for _ in range(self._substeps):
            mjw.step(self._m, self._d)
        self._qpos_t = wp.to_torch(self._d.qpos)
        self._qvel_t = wp.to_torch(self._d.qvel)
        self._ctrl_t = wp.to_torch(self._d.ctrl)
        self._ctrl_lo_t = torch.tensor(self._ctrl_lo, dtype=torch.float32, device=self.device)
        self._ctrl_hi_t = torch.tensor(self._ctrl_hi, dtype=torch.float32, device=self.device)

    def _reset_idx(self, env_idx):
        idx = env_idx.cpu().numpy()
        qp = self._d.qpos.numpy()
        qv = self._d.qvel.numpy()
        qp[idx] = self._states0.qpos[0]
        qv[idx] = self._states0.qvel[0]
        wp.copy(self._d.qpos, wp.array(qp, dtype=float))
        wp.copy(self._d.qvel, wp.array(qv, dtype=float))

    def _apply_action(self, action):
        # Map [-1, 1] to [ctrl_lo, ctrl_hi]
        ctrl = self._ctrl_lo_t + (action + 1.0) * 0.5 * (self._ctrl_hi_t - self._ctrl_lo_t)
        self._ctrl_t.copy_(ctrl)
        if self._graph is None:
            with wp.ScopedCapture() as capture:
                for _ in range(self._substeps):
                    mjw.step(self._m, self._d)
            self._graph = capture.graph
        wp.capture_launch(self._graph)

    def _observe(self):
        qpos = self._qpos_t
        qvel = self._qvel_t
        arm_q = qpos[:, self._arm_ids]
        arm_qd = qvel[:, :7]
        fingers = qpos[:, self._finger_ids]
        opening = (fingers[:, 0] - fingers[:, 1]).unsqueeze(1) / 2.0
        return torch.cat([arm_q, arm_qd, opening], dim=1)

    def _evaluate(self, fresh=None, update=True):
        return {"success": torch.zeros(self.num_envs, dtype=torch.bool, device=self.device),
                "elapsed_steps": self.elapsed_steps.clone()}

    def _reward(self, info):
        return torch.zeros(self.num_envs, device=self.device)

    def _sim_error(self):
        return ~torch.isfinite(self._qpos_t).all(dim=1)
