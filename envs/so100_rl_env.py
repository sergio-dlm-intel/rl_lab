from pathlib import Path

import gymnasium as gym
import mujoco
import mujoco.viewer
import numpy as np
from gymnasium import spaces

from envs.so100_mdp_utils import (
    compute_reward,
    get_obs,
    process_action,
    reset_robot,
    reset_object_position,
    reset_goal_position,
)


class SO100RLEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, xml_path: Path, render_mode=None):
        super().__init__()

        self.xml_path = Path(xml_path)
        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)

        self.render_mode = render_mode
        self.viewer = None
        self.renderer = None

        # Timing
        self.sim_timestep = self.model.opt.timestep
        self.ctrl_decimation = 50
        self.ctrl_timestep = self.sim_timestep * self.ctrl_decimation
        self.max_episode_length_s = 10  # longer episodes for pick-and-place
        self.max_episode_length = int(self.max_episode_length_s / self.ctrl_timestep)
        self.current_step = 0

        # Default robot configuration
        self.default_qpos = np.array(
            [0.0, -1.57, 1.0, 1.0, 0.0, 0.02239],
            dtype=np.float64,
        )

        # Precomputed indices for the object freejoint and goal mocap body
        obj_jnt_id = self.model.joint("object_joint").id
        self._obj_qposadr = self.model.jnt_qposadr[obj_jnt_id]
        self._obj_dofadr  = self.model.jnt_dofadr[obj_jnt_id]
        self._goal_mocap_id = self.model.body_mocapid[self.model.body("goal").id]

        # Jaw pad geoms used for contact-based grasp detection
        self._fixed_pad_ids  = {self.model.geom(f"fixed_jaw_pad_{i}").id  for i in range(1, 5)}
        self._moving_pad_ids = {self.model.geom(f"moving_jaw_pad_{i}").id for i in range(1, 5)}
        self._obj_geom_id = self.model.geom("object_geom").id

        # Task distances / grasp state (updated each step, exposed via info dict)
        self.ee_to_obj_dist  = 0.0
        self.obj_to_goal_dist = 0.0
        self.grasp_score = 0.0

        # Spaces — derived from a cold _get_obs call
        obs = self._get_obs()
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=obs.shape,
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(6,),
            dtype=np.float32,
        )

        self.state_dim  = self.observation_space.shape[0]
        self.action_dim = self.action_space.shape[0]

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        mujoco.mj_resetData(self.model, self.data)

        # Reset only the 6 robot joints (qpos[:6]); freejoint is set separately
        self.data.qpos[:6] = reset_robot(self.default_qpos)
        mujoco.mj_forward(self.model, self.data)

        base_pos = self.data.body("Base").xpos.copy()

        # Randomize object position on the floor
        obj_pos = reset_object_position(base_pos)
        self.data.qpos[self._obj_qposadr    :self._obj_qposadr + 3] = obj_pos
        self.data.qpos[self._obj_qposadr + 3:self._obj_qposadr + 7] = [1, 0, 0, 0]
        self.data.qvel[self._obj_dofadr     :self._obj_dofadr  + 6] = 0.0

        # Randomize goal position on the floor, away from object
        goal_pos = reset_goal_position(base_pos, obj_pos)
        self.data.mocap_pos[self._goal_mocap_id] = goal_pos

        mujoco.mj_forward(self.model, self.data)

        self.current_step    = 0
        self.ee_to_obj_dist  = 0.0
        self.obj_to_goal_dist = 0.0
        self.grasp_score = 0.0

        obs = self._get_obs()
        return obs, {}

    def _process_action(self, action: np.ndarray) -> np.ndarray:
        # jnt_range includes the object freejoint; slice to the 6 actuated robot joints only
        return process_action(action, self.model.jnt_range[:6])

    def _compute_grasp_score(self) -> float:
        """
        Fraction of jaw sides (fixed/moving) with at least one pad touching the
        object: 0.0, 0.5, or 1.0. Requiring both sides distinguishes a pinch
        from a one-finger push.
        """
        fixed = moving = False
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            if contact.geom1 == self._obj_geom_id:
                other = contact.geom2
            elif contact.geom2 == self._obj_geom_id:
                other = contact.geom1
            else:
                continue
            fixed  |= other in self._fixed_pad_ids
            moving |= other in self._moving_pad_ids
        return 0.5 * (float(fixed) + float(moving))

    def _compute_reward(self) -> float:
        q_vel = self.data.qvel.flat[:].copy()
        obj_z = float(self.data.body("object").xpos[2])
        return compute_reward(
            self.ee_to_obj_dist, self.obj_to_goal_dist, obj_z, q_vel, self.grasp_score
        )

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        self.data.ctrl[:] = self._process_action(action)

        for _ in range(self.ctrl_decimation):
            mujoco.mj_step(self.model, self.data)

        ee_pos   = self.data.site("ee_site").xpos
        obj_pos  = self.data.body("object").xpos
        goal_pos = self.data.mocap_pos[self._goal_mocap_id]

        self.ee_to_obj_dist   = float(np.linalg.norm(ee_pos  - obj_pos))
        self.obj_to_goal_dist = float(np.linalg.norm(obj_pos - goal_pos))
        self.grasp_score      = self._compute_grasp_score()

        reward = self._compute_reward()

        self.current_step += 1
        terminated = False
        truncated  = self.current_step >= self.max_episode_length

        obs = self._get_obs()

        if self.render_mode == "human":
            self.render()

        info = {
            "ee_to_obj_dist":   self.ee_to_obj_dist,
            "obj_to_goal_dist": self.obj_to_goal_dist,
            "grasp_score":      self.grasp_score,
        }
        return obs, reward, terminated, truncated, info

    def _get_obs(self) -> np.ndarray:
        qpos      = self.data.qpos.flat[:].copy()
        ee_pos_w  = self.data.site("ee_site").xpos.copy()
        ee_rot_w  = self.data.site("ee_site").xmat.reshape(3, 3).copy()
        base_pos_w = self.data.body("Base").xpos.copy()
        base_rot_w = self.data.body("Base").xmat.reshape(3, 3).copy()
        obj_pos_w  = self.data.body("object").xpos.copy()
        goal_pos_w = self.data.mocap_pos[self._goal_mocap_id].copy()

        return get_obs(
            qpos=qpos,
            ee_pos_w=ee_pos_w,
            ee_rot_w=ee_rot_w,
            base_pos_w=base_pos_w,
            base_rot_w=base_rot_w,
            obj_pos_w=obj_pos_w,
            goal_pos_w=goal_pos_w,
            grasp_score=self.grasp_score,
        )

    def render(self):
        if self.render_mode == "human":
            if self.viewer is None:
                self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self.viewer.sync()
            return None

        if self.render_mode == "rgb_array":
            if self.renderer is None:
                self.renderer = mujoco.Renderer(self.model, height=480, width=640)
            self.renderer.update_scene(self.data)
            return self.renderer.render()

        return None

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
