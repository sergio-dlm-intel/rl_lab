"""
Frozen evaluation protocol (Peldaño 0).

This module is the single, deterministic evaluation instrument shared by every
stage of the SwiftTD/perception project. The privileged baseline, the visual
policy (Peldaño 1) and the SwiftTD critic (Peldaño 2) must all be scored with
`evaluate(...)` and the constants below — otherwise their numbers are not
comparable. Do not change the frozen constants after the baseline is measured;
see PROTOCOL.md.

Three properties are load-bearing, and each was established by measurement on
PickCubeSO100-v1 with the iter_1500 seed-42 checkpoint:

1. UNBIASED EPISODE SAMPLING. The eval env runs with ignore_terminations=False,
   so a successful episode ends at ~32 steps while a failure runs the full 50.
   Collecting "the first N episodes to finish" therefore over-samples successes:
   the same checkpoint scored 0.470 at N=100 but 0.375 over the complete first
   wave of 128. `evaluate` now gives every env an identical quota of k =
   n_episodes // num_envs episodes, so episode duration cannot bias the sample.
   n_episodes must be a multiple of the env count.

2. RECONFIGURE ON RESET. `env.reset(seed=...)` alone does not clear residual
   GPU-sim state, so a reused env is not reproducible: four consecutive calls on
   one env returned 0.383 / 0.469 / 0.453 / 0.414 for a single checkpoint, and
   repeating the reset did not help. Resetting with
   options={"reconfigure": True} rebuilds the scene and restores bit-exact
   repeatability (6/6 identical), at ~2 s per evaluation. The noise floor of
   this protocol is therefore 0, not a measured spread.

3. DUAL MODE. The actor's log_std is pinned at its floor (std = 0.301) for
   effectively all of training, so the sampled policy and the policy mean are
   materially different controllers: 0.477 vs 0.414 success on this checkpoint.
   `deterministic` is the headline (it is what you would deploy, and what the
   literature reports); `stochastic` is the policy as actually trained, and is
   what makes the train/eval curves commensurable. Report both; freeze both.

Design notes grounded in the ManiSkill env schema:
  * The eval env is built with auto_reset=True, so at the terminal step the
    top-level `info["success"]` / `info["elapsed_steps"]` already belong to the
    NEXT (freshly reset) episode. The finished episode's truth lives in
    `info["final_info"]` instead.
  * `steps_to_success` is therefore tracked per step: top-level info updates it
    for non-terminal steps, and `final_info` catches a success that lands
    exactly on the last step. It is defined ONLY over successful episodes
    (mean length-to-first-success); failures never enter this average.
"""

from dataclasses import dataclass

import numpy as np
import torch

# ---- Frozen protocol constants (do not change after baseline is measured) ----
# Evaluation seeds live in a range that training must never use, so eval
# placements can never leak into the training distribution.
EVAL_SEED_BASE = 90_000
# Seeds the action noise of the stochastic pass. Also in the reserved range, and
# distinct from EVAL_SEED_BASE so action noise and env placement never share a
# stream.
EVAL_ACTION_SEED = 90_017
# Must be a multiple of the eval env count (num_eval_envs = 128) so every env
# contributes the same number of episodes. See property 1 above.
DEFAULT_N_EVAL_EPISODES = 128
# Safety cap so a degenerate policy that somehow never ends an episode cannot
# spin forever. max_episode_steps is 50; this leaves generous head-room.
_MAX_EVAL_STEPS = 10_000


@dataclass
class EvalMetrics:
    """Per-episode arrays are kept so callers can compute confidence intervals."""

    success_rate: float
    mean_return: float
    mean_length: float
    # Mean steps-to-first-success over successful episodes only (nan if none).
    mean_steps_to_success: float
    n_episodes: int
    n_success: int
    returns: np.ndarray          # (n_episodes,)
    lengths: np.ndarray          # (n_episodes,)
    successes: np.ndarray        # (n_episodes,) in {0.0, 1.0}
    steps_to_success: np.ndarray  # (n_success,)


@dataclass
class EvalResult:
    """
    Both scoring modes for one checkpoint.

    `deterministic` is the headline metric. The bare `success_rate` /
    `mean_return` / ... attributes forward to it, so call sites that only care
    about the headline read unchanged.
    """

    deterministic: EvalMetrics
    stochastic: EvalMetrics

    @property
    def success_rate(self) -> float:
        return self.deterministic.success_rate

    @property
    def mean_return(self) -> float:
        return self.deterministic.mean_return

    @property
    def mean_length(self) -> float:
        return self.deterministic.mean_length

    @property
    def mean_steps_to_success(self) -> float:
        return self.deterministic.mean_steps_to_success

    @property
    def n_episodes(self) -> int:
        return self.deterministic.n_episodes

    @property
    def n_success(self) -> int:
        return self.deterministic.n_success


def _empty_metrics() -> EvalMetrics:
    empty = np.empty(0, dtype=np.float32)
    return EvalMetrics(
        success_rate=0.0,
        mean_return=0.0,
        mean_length=0.0,
        mean_steps_to_success=float("nan"),
        n_episodes=0,
        n_success=0,
        returns=empty,
        lengths=empty,
        successes=empty,
        steps_to_success=empty,
    )


def _score(agent, env, episodes_per_env: int, seed_base: int, generator) -> EvalMetrics:
    """
    Run exactly `episodes_per_env` episodes in every env and score them.

    `generator` is None for the deterministic pass (the policy mean), or a
    seeded torch.Generator for the stochastic pass (the policy as trained).
    """
    num_envs = env.num_envs
    # Per-env buffers keep the quota exact and make the output order
    # deterministic (env 0's episodes, then env 1's, ...) regardless of the
    # order in which episodes happen to finish.
    per_env: list[list[tuple[float, float, float, float]]] = [
        [] for _ in range(num_envs)
    ]

    log_std = agent.actor.log_std
    steps = 0
    with torch.inference_mode():
        # reconfigure=True rebuilds the scene; without it a reused env carries
        # residual sim state and this function is not reproducible. See the
        # module docstring, property 2.
        obs, _ = env.reset(seed=seed_base, options={"reconfigure": True})

        counts = torch.zeros(num_envs, dtype=torch.long, device=env.device)
        # nan = no success recorded yet in the current episode
        first_success_step = torch.full(
            (num_envs,), float("nan"), device=env.device
        )

        while int(counts.min()) < episodes_per_env and steps < _MAX_EVAL_STEPS:
            mu = agent.predict_action(obs)
            if generator is None:
                action = mu
            else:
                noise = torch.randn(
                    mu.shape, generator=generator, device=mu.device, dtype=mu.dtype
                )
                action = torch.clamp(mu + torch.exp(log_std) * noise, -1.0, 1.0)

            obs, _, terminated, truncated, infos = env.step(action)
            steps += 1
            done = terminated | truncated

            success = infos["success"]
            elapsed = infos["elapsed_steps"]

            # Non-terminal steps: top-level info still describes the live
            # episode, so record the first step at which it succeeds.
            live_new = (~done) & success & torch.isnan(first_success_step)
            first_success_step[live_new] = elapsed[live_new].to(first_success_step.dtype)

            if "final_info" in infos:
                final = infos["final_info"]
                episode = final["episode"]

                # Catch a success that lands exactly on the terminal step, whose
                # top-level info has already been overwritten by the auto-reset.
                final_new = (
                    done & final["success"] & torch.isnan(first_success_step)
                )
                first_success_step[final_new] = final["elapsed_steps"][final_new].to(
                    first_success_step.dtype
                )

                # Only envs that have not yet filled their quota contribute, so
                # short (successful) episodes cannot crowd out long ones.
                accept = done & (counts < episodes_per_env)
                if accept.any():
                    idx = torch.nonzero(accept, as_tuple=False).flatten().tolist()
                    ep_return = episode["return"]
                    ep_len = episode["episode_len"]
                    ep_success = episode["success_once"].float()
                    for i in idx:
                        per_env[i].append(
                            (
                                float(ep_return[i]),
                                float(ep_len[i]),
                                float(ep_success[i]),
                                float(first_success_step[i]),
                            )
                        )
                    counts[accept] += 1

                # New episodes have started in the done slots; clear their marker.
                first_success_step[done] = float("nan")

    flat = [rec for env_records in per_env for rec in env_records]
    if not flat:
        return _empty_metrics()

    arr = np.asarray(flat, dtype=np.float32)
    returns_np, lengths_np, successes_np, sts_all = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    # steps_to_success is defined only over successful episodes; failures would
    # otherwise measure "how long it takes to give up".
    sts_np = sts_all[successes_np > 0.5]
    sts_np = sts_np[~np.isnan(sts_np)]

    return EvalMetrics(
        success_rate=float(successes_np.mean()),
        mean_return=float(returns_np.mean()),
        mean_length=float(lengths_np.mean()),
        mean_steps_to_success=float(sts_np.mean()) if sts_np.size else float("nan"),
        n_episodes=int(returns_np.shape[0]),
        n_success=int(successes_np.sum()),
        returns=returns_np,
        lengths=lengths_np,
        successes=successes_np,
        steps_to_success=sts_np,
    )


def evaluate(
    agent,
    env,
    n_episodes: int = DEFAULT_N_EVAL_EPISODES,
    seed_base: int = EVAL_SEED_BASE,
    action_seed: int = EVAL_ACTION_SEED,
) -> EvalResult:
    """
    Score `agent` on `env` over exactly `n_episodes` episodes, twice: once with
    the policy mean (headline) and once with the policy as trained.

    `env` must follow the rl_lab.envs.vector_env.VectorTaskEnv contract (auto-reset, `final_info["episode"]`);
    its observations may be a tensor or a dict of tensors, passed to the agent as they are.
    `agent` must
    expose a deterministic `predict_action(obs)` (the policy mean, no sampling)
    and an `actor.log_std` parameter.

    `n_episodes` must be a multiple of `env.num_envs` so every env contributes
    the same quota; see property 1 in the module docstring.
    """
    num_envs = env.num_envs
    if n_episodes % num_envs != 0:
        raise ValueError(
            f"n_episodes ({n_episodes}) must be a multiple of the eval env count "
            f"({num_envs}) so every env contributes an equal quota. Successful "
            f"episodes end early, so an uneven split silently over-samples them."
        )
    episodes_per_env = n_episodes // num_envs

    # Preserve and restore the agent's train/eval mode so the caller (e.g. the
    # training loop) is not left in the wrong mode.
    was_training = agent.actor.training
    agent.eval_mode()
    try:
        deterministic = _score(agent, env, episodes_per_env, seed_base, None)

        generator = torch.Generator(device=agent.device)
        generator.manual_seed(action_seed)
        stochastic = _score(agent, env, episodes_per_env, seed_base, generator)
    finally:
        if was_training:
            agent.train_mode()

    return EvalResult(deterministic=deterministic, stochastic=stochastic)
