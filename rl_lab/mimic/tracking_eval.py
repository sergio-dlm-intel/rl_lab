"""Held-out evaluation for the Stack tracking task (#8).

Runs a policy on a StackTrackingEnv built with held-out references and reports:
  - task_success_rate: fraction of episodes where cubeA ended on cubeB (robosuite check)
  - mean normalised return: mean(episode_return / ref_length) across episodes
  - tracking_failure_rate: fraction terminated by tracking error (info["success"])

The function accepts a pre-built env so the caller controls which references are held out.
"""

from dataclasses import dataclass

import numpy as np
import torch

_MAX_EVAL_STEPS = 10_000


@dataclass
class TrackingEvalResult:
    task_success_rate: float
    tracking_failure_rate: float
    mean_return: float
    mean_normalised_return: float
    mean_length: float
    n_episodes: int
    returns: np.ndarray
    normalised_returns: np.ndarray
    task_successes: np.ndarray


def evaluate_tracking(agent, env, episodes_per_env: int = 1, seed: int = 90_100) -> TrackingEvalResult:
    """Score *agent* on *env* for held-out tracking evaluation.

    Unlike the frozen ``rl_lab.rl.evaluation``, this reads ``task_success_once``
    (robosuite Stack check) and normalises returns by reference length.

    Parameters
    ----------
    agent : PPOAgent-like with ``predict_action`` and ``actor``.
    env : StackTrackingEnv (VectorTaskEnv contract, with ``task_success_once``).
    episodes_per_env : number of complete episodes to collect per env.
    seed : reset seed for reproducibility.
    """
    num_envs = env.num_envs

    per_env: list[list[tuple[float, float, float, float]]] = [[] for _ in range(num_envs)]

    was_training = agent.actor.training
    agent.eval_mode()
    steps = 0
    try:
        with torch.inference_mode():
            obs, _ = env.reset(seed=seed)
            counts = torch.zeros(num_envs, dtype=torch.long, device=env.device)

            while int(counts.min()) < episodes_per_env and steps < _MAX_EVAL_STEPS:
                action = agent.predict_action(obs)
                obs, _, terminated, truncated, info = env.step(action)
                steps += 1

                done = terminated | truncated
                if "final_info" in info:
                    final = info["final_info"]
                    ep = final["episode"]
                    accept = done & (counts < episodes_per_env)
                    if accept.any():
                        idx = torch.nonzero(accept, as_tuple=False).flatten().tolist()
                        for i in idx:
                            ep_return = float(ep["return"][i])
                            ep_len = float(ep["episode_len"][i])
                            task_ok = float(ep["task_success_once"][i])
                            track_fail = float(ep["success_once"][i])
                            per_env[i].append((ep_return, ep_len, task_ok, track_fail))
                        counts[accept] += 1
    finally:
        if was_training:
            agent.train_mode()

    flat = [rec for env_recs in per_env for rec in env_recs]
    if not flat:
        empty = np.empty(0, dtype=np.float32)
        return TrackingEvalResult(
            task_success_rate=0.0, tracking_failure_rate=0.0,
            mean_return=0.0, mean_normalised_return=0.0, mean_length=0.0,
            n_episodes=0, returns=empty, normalised_returns=empty, task_successes=empty,
        )

    arr = np.asarray(flat, dtype=np.float32)
    returns_np = arr[:, 0]
    lengths_np = arr[:, 1]
    task_succ_np = arr[:, 2]
    track_fail_np = arr[:, 3]
    norm_returns_np = returns_np / np.maximum(lengths_np, 1.0)

    return TrackingEvalResult(
        task_success_rate=float(task_succ_np.mean()),
        tracking_failure_rate=float(track_fail_np.mean()),
        mean_return=float(returns_np.mean()),
        mean_normalised_return=float(norm_returns_np.mean()),
        mean_length=float(lengths_np.mean()),
        n_episodes=len(flat),
        returns=returns_np,
        normalised_returns=norm_returns_np,
        task_successes=task_succ_np,
    )
