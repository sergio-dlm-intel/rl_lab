"""
The batched env contract every rl_lab env exposes, so PPOAgent, the training loop and the frozen
rl_lab.rl.evaluation run on any simulator. Semantics are ManiSkillVectorEnv(auto_reset=True, record_metrics=True):

  reset(seed=, options=) -> (obs, info); options={"env_idx": idx} resets only those envs; any other options
      (e.g. {"reconfigure": True}) reset all of them.
  step(action) -> (obs, reward, terminated, truncated, info), with a same-step auto-reset of finished envs:
      obs is then the new episode's first observation, the finished one is info["final_observation"], and its
      info is info["final_info"]. info["episode"] holds return / episode_len / reward / success_once.
  An env whose simulation diverges (sim error, non-finite or exploding observation or reward) is truncated with
  reward 0 and its last healthy observation, and flagged in info["sim_error"], so no NaN reaches the learner.

Subclasses implement the hooks below; info from _evaluate must contain "success" and "elapsed_steps".
"""

import gymnasium as gym
import numpy as np
import torch

OBS_LIMIT = 1e3  # no healthy observation comes near this (positions < 2 m, normalised torques ~1)


class VectorTaskEnv:
    def __init__(self, num_envs, obs_dim, act_dim, device, control_timestep, max_episode_steps, ignore_terminations):
        self.num_envs = num_envs
        self.device = device
        self.control_timestep = control_timestep
        self.max_episode_steps = max_episode_steps
        self.ignore_terminations = ignore_terminations
        self.single_observation_space = gym.spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)
        self.single_action_space = gym.spaces.Box(-1.0, 1.0, (act_dim,), np.float32)
        self.observation_space = gym.vector.utils.batch_space(self.single_observation_space, num_envs)
        self.action_space = gym.vector.utils.batch_space(self.single_action_space, num_envs)
        self._all = torch.arange(num_envs, device=device)
        self._rng = torch.Generator(device=device)
        self._rng.manual_seed(0)
        self.elapsed_steps = torch.zeros(num_envs, dtype=torch.int32, device=device)
        self.returns = torch.zeros(num_envs, device=device)
        self.success_once = torch.zeros(num_envs, dtype=torch.bool, device=device)

    # ------------------------------------------------------------------ hooks

    def _reset_idx(self, env_idx):
        """Start new episodes in env_idx, drawing from self._rng."""
        raise NotImplementedError

    def _apply_action(self, action):
        """Apply a (num_envs, act_dim) action in [-1, 1] and advance the simulation by one control step."""
        raise NotImplementedError

    def _evaluate(self, fresh=None, update=True):
        """Info dict for the current state. fresh: envs reset just now; update=False must not advance task latches."""
        raise NotImplementedError

    def _observe(self):
        raise NotImplementedError

    def _reward(self, info):
        raise NotImplementedError

    def _sim_error(self):
        """(num_envs,) bool: envs the simulator itself reports as diverged."""
        return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    # ------------------------------------------------------------------ contract

    def reset(self, *, seed=None, options=None):
        options = options or {}
        if seed is not None:
            self._rng.manual_seed(seed)
        env_idx = options.get("env_idx")
        env_idx = self._all if env_idx is None else torch.as_tensor(env_idx, device=self.device).flatten()
        self._reset_idx(env_idx)
        self.elapsed_steps[env_idx] = 0
        self.returns[env_idx] = 0.0
        self.success_once[env_idx] = False
        self._last_obs = self._observe()
        return self._last_obs, self._evaluate(fresh=env_idx, update=False)

    def step(self, action):
        action = torch.as_tensor(action, dtype=torch.float32, device=self.device).clamp(-1.0, 1.0)
        self._apply_action(action)
        self.elapsed_steps += 1

        info = self._evaluate()
        obs = self._observe()
        reward = self._reward(info)
        sim_error = (
            self._sim_error()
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
        raise NotImplementedError

    def close(self):
        pass
