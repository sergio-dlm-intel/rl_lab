"""
Training script for PPO on ManiSkill's PickCubeSO100-v1 task with GPU-parallel
environments. Rollouts, observations, and gradient updates all stay on the GPU.
"""

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import torch
from torch.utils.tensorboard import SummaryWriter

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

import mani_skill.envs  # noqa: F401  (registers ManiSkill tasks with gym)
from mani_skill.utils.wrappers.flatten import FlattenActionSpaceWrapper
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv

from src.ex3_ppo import PPOAgent
from src.ex3_ppo_config import PPO_MANISKILL_PARAMETERS
from rl.buffers import VecRolloutBuffer
from rl.common import ensure_dir, set_seed
from rl.evaluation import evaluate, DEFAULT_N_EVAL_EPISODES


def make_vec_env(config, num_envs, sim_backend, ignore_terminations=True):
    """
    Build a GPU-parallel vector env.

    `ignore_terminations=True` (the training default) models the task as
    infinite-horizon: success no longer ends the episode. This matters a lot
    here. ManiSkill sets terminated = success, and with terminations honoured a
    successful episode's value is just its terminal reward (1.0 normalized),
    while grasping the cube and stalling on the table pays 0.53/step forever,
    i.e. 0.53/(1 - gamma) — 2.65 at gamma=0.8. Finishing the task was therefore
    worth 2.65x LESS than never finishing, and PPO correctly learned to hover at
    the goal without ever settling. Letting the episode run on means the agent
    actually collects reward 1.0/step after succeeding, so the critic learns
    V(success) ~ 1/(1 - gamma) from realized returns and success finally
    dominates stalling. The argument is gamma-independent: the ratio of the two
    values is 1.0/0.53 at any discount. Only the scale moves, so raising gamma
    inflates the value targets (5.0 at 0.8, 20.0 at 0.95) and with them the
    value loss — which is why the update logs actor and critic gradient norms
    separately.

    Bootstrapping V(s_final) at terminations instead (what the official
    ManiSkill baseline does) only gets partway there: success states are
    terminal, so the critic never sees a return target for them and its
    extrapolation lands near 3.0 -- barely above the 2.65 stall. Measured on
    this task it stayed at ~1% success while this setting reached ~30%.
    """
    env = gym.make(
        config["env_id"],
        num_envs=num_envs,
        obs_mode=config["obs_mode"],
        control_mode=config["control_mode"],
        reward_mode=config["reward_mode"],
        sim_backend=sim_backend,
    )
    if isinstance(env.action_space, gym.spaces.Dict):
        env = FlattenActionSpaceWrapper(env)
    return ManiSkillVectorEnv(
        env,
        auto_reset=True,
        ignore_terminations=ignore_terminations,
        record_metrics=True,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Train PPO on ManiSkill PickCubeSO100-v1 with GPU-parallel envs."
    )
    parser.add_argument(
        "--resume",
        nargs="?",
        const="latest",
        default=None,
        metavar="CHECKPOINT",
        help=(
            "Resume training from a checkpoint. With no value, resumes from the "
            "largest-iteration checkpoint of the most recent run under "
            "logs/ppo_maniskill/. With a path, resumes from that checkpoint. "
            "Training continues in the checkpoint's run directory."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "Random seed. Overrides the value in PPO_MANISKILL_PARAMETERS. "
            "Used to launch comparable multi-seed baseline runs; the seed is "
            "embedded in the run directory name."
        ),
    )
    parser.add_argument(
        "--total_iterations",
        type=int,
        default=None,
        help=(
            "Number of training iterations. Overrides the config value. "
            "Useful for shorter reproduction runs."
        ),
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=None,
        help=(
            "Discount factor. Overrides the config value and is embedded in the "
            "run directory name. gamma sets how much of the task the critic can "
            "see: at 0.8 the effective horizon is 5 steps against a success that "
            "lands at ~32, so V is dominated by the current shaped reward; at "
            "0.95 it is 20 and V has to integrate over the episode."
        ),
    )
    parser.add_argument(
        "--track",
        action="store_true",
        help=(
            "Log to Weights & Biases in addition to TensorBoard. Enables "
            "multi-seed aggregation and switching the x-axis between env-steps "
            "and wall-clock time. Requires `wandb login` once."
        ),
    )
    parser.add_argument(
        "--wandb_project",
        type=str,
        default="swifttd-percepcion",
        help="W&B project name (used only with --track).",
    )
    parser.add_argument(
        "--wandb_entity",
        type=str,
        default=None,
        help="W&B entity/team (used only with --track). Defaults to your login.",
    )
    parser.add_argument(
        "--wandb_group",
        type=str,
        default=None,
        help=(
            "W&B group (used only with --track). Give the same group to the "
            "seeds of one experiment so W&B aggregates them (mean +/- std)."
        ),
    )
    args = parser.parse_args()

    config = PPO_MANISKILL_PARAMETERS

    seed = config["seed"] if args.seed is None else args.seed
    num_envs = config["num_envs"]
    num_steps = config["num_steps"]
    total_iterations = (
        config["total_iterations"] if args.total_iterations is None else args.total_iterations
    )
    gamma = config["gamma"] if args.gamma is None else args.gamma
    gae_lambda = config["gae_lambda"]
    save_interval = config["save_interval"]
    eval_interval = config["eval_interval"]

    set_seed(seed)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        sim_backend = "physx_cuda"
        print(f"Using device: cuda ({torch.cuda.get_device_name(0)})")
    else:
        device = torch.device("cpu")
        sim_backend = "physx_cpu"
        print("Using device: cpu")

    env = make_vec_env(config, num_envs, sim_backend)
    # Eval keeps terminate-on-success so the frozen Peldano 0 protocol (episode
    # lengths, steps_to_success) measures exactly what it measured before. Only
    # the training dynamics change above; success_once is unaffected either way.
    eval_env = make_vec_env(
        config, config["num_eval_envs"], sim_backend, ignore_terminations=False
    )

    obs_dim = env.single_observation_space.shape[0]
    act_dim = env.single_action_space.shape[0]
    print(f"env={config['env_id']} num_envs={num_envs} obs_dim={obs_dim} act_dim={act_dim}")

    agent = PPOAgent(
        obs_dim=obs_dim,
        act_dim=act_dim,
        hidden_sizes=config["hidden_sizes"],
        n_steps=num_steps * num_envs,  # flattened rollout size for minibatching
        mini_batch_size=config["mini_batch_size"],
        n_epochs=config["n_epochs"],
        gamma=gamma,
        gae_lambda=gae_lambda,
        surrogate_loss_coeff=config["surrogate_loss_coeff"],
        value_loss_coeff=config["value_loss_coeff"],
        entropy_coeff=config["entropy_coeff"],
        clip_ratio=config["clip_ratio"],
        learning_rate=config["learning_rate"],
        target_kl=config["target_kl"],
        max_grad_norm=config["max_grad_norm"],
        min_lr=config.get("min_lr", 1e-5),
        max_lr=config.get("max_lr", 1e-3),
        device=device,
    )

    buffer = VecRolloutBuffer(
        obs_dim=obs_dim,
        act_dim=act_dim,
        num_steps=num_steps,
        num_envs=num_envs,
        gamma=gamma,
        gae_lambda=gae_lambda,
        device=device,
    )

    log_dir = ROOT_DIR / "logs" / "ppo_maniskill"

    start_iteration = 0
    if args.resume is not None:
        if args.resume == "latest":
            from scripts.eval_ppo_maniskill import find_latest_checkpoint

            checkpoint_path = find_latest_checkpoint(log_dir)
        else:
            checkpoint_path = Path(args.resume).expanduser().resolve()
            if not checkpoint_path.exists():
                raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        start_iteration = agent.load(str(checkpoint_path))
        set_seed(seed + start_iteration)
        if start_iteration >= total_iterations:
            raise ValueError(
                f"Checkpoint is already at iteration {start_iteration}; "
                f"increase total_iterations ({total_iterations}) to continue."
            )
        # Continue in the checkpoint's run directory so TensorBoard curves
        # and future checkpoints stay in one place.
        run_dir = checkpoint_path.parent
        print(
            f"Resuming from {checkpoint_path} at iteration {start_iteration} "
            f"(learning_rate={agent.learning_rate:.2e})"
        )
    else:
        run_name = (
            datetime.now().strftime("%y_%m_%d_%H_%M_%S_model")
            + f"_seed{seed}_gamma{gamma:g}"
        )
        run_dir = ensure_dir(log_dir / run_name)

    writer = SummaryWriter(log_dir=run_dir)

    if args.track:
        import wandb

        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            group=args.wandb_group,
            name=run_dir.name,
            id=run_dir.name,
            resume="allow",
            config={
                **config,
                "seed": seed,
                "total_iterations": total_iterations,
                "gamma": gamma,
            },
            dir=str(run_dir),
        )
        # Make env-steps the default x-axis; wall_time_s stays selectable in the
        # UI so the same curve can be read against compute instead of samples.
        wandb.define_metric("env_step")
        wandb.define_metric("wall_time_s")
        wandb.define_metric("*", step_metric="env_step")

    # Cumulative wall-clock seconds of training work (rollout + update + eval),
    # so curves can be plotted against compute time, not just env-steps. Resets
    # to 0 on resume (baseline seed runs are launched fresh, not resumed).
    cumulative_wall_time = 0.0

    # Offset the seed on resume so the continued run does not replay the
    # same rollout randomness the original run already consumed.
    obs, _ = env.reset(seed=seed + start_iteration)

    for it in range(start_iteration, total_iterations):
        agent.train_mode()
        iter_start = time.time()

        # Per-iteration training episode stats, gathered from finished episodes
        ep_returns = []
        ep_successes = []

        with torch.inference_mode():
            for _ in range(num_steps):
                action_raw, action_env, value, logp, mu, std = agent.select_action(obs)
                next_obs, reward, terminated, truncated, infos = env.step(action_env)
                done = terminated | truncated

                buffer.store(
                    obs=obs,
                    act=action_raw,
                    rew=reward,
                    done=done,
                    val=value,
                    logp=logp,
                    mu=mu,
                    std=std,
                )

                if "final_observation" in infos:
                    # Bootstrap V(s_final) for every finished episode. With the
                    # training env built with ignore_terminations=True nothing
                    # ever terminates, so `done` is exactly `truncated` here;
                    # masking on `done` keeps this correct if terminate-on-
                    # success is ever switched back on (see make_vec_env).
                    if done.any():
                        final_vals = agent.critic(infos["final_observation"][done])
                        buffer.set_final_values(done, final_vals)
                    episode = infos["final_info"]["episode"]
                    ep_returns.extend(episode["return"][done].tolist())
                    ep_successes.extend(episode["success_once"][done].float().tolist())

                obs = next_obs

        # Outside inference mode: tensors produced from here on feed the
        # backward pass, and inference tensors cannot be saved for backward.
        with torch.no_grad():
            buffer.compute_returns(agent.critic(obs).view(-1))
        rollout_batch = buffer.get(device=device)

        stats = agent.update(rollout_batch)
        iteration = it + 1
        global_step = num_steps * num_envs * iteration
        sps = int(num_steps * num_envs / (time.time() - iter_start))

        # Gather every scalar for this iteration into one dict, then emit it to
        # both backends at the end. Metrics are keyed by env-steps (global_step)
        # so the primary x-axis is sample count; wall-clock is logged alongside
        # as a second, selectable axis.
        metrics = {
            "train/steps_per_second": sps,
            "train/learning_rate": agent.learning_rate,
            "train/global_action_std": agent.actor.action_std.mean().item(),
            "train/mean_kl": float(stats.mean_kl),
            "train/mean_surrogate_loss": stats.mean_surrogate_loss,
            "train/mean_value_loss": stats.mean_value_loss,
            "train/mean_entropy": stats.mean_entropy,
            # Pre-clip gradient norms, logged separately because actor and
            # critic share a single clip_grad_norm_ over the chained parameters.
            # Raising gamma inflates return targets and hence the value loss, so
            # without this it is impossible to tell a genuine gamma effect from
            # the critic crowding the actor out of the shared norm budget.
            "train/grad_norm_actor": stats.mean_grad_norm_actor,
            "train/grad_norm_critic": stats.mean_grad_norm_critic,
        }

        log_line = (
            f"[PPO-ManiSkill] iteration={iteration}/{total_iterations} "
            f"step={global_step} "
            f"sps={sps} "
            f"learning_rate={agent.learning_rate:.2e} "
            f"global_std={agent.actor.action_std.mean().item():.4f} "
            f"mean_kl={stats.mean_kl:.4f} "
            f"mean_surrogate_loss={stats.mean_surrogate_loss:.4f} "
            f"mean_value_loss={stats.mean_value_loss:.4f} "
            f"mean_entropy={stats.mean_entropy:.4f}"
        )

        if ep_returns:
            mean_return = sum(ep_returns) / len(ep_returns)
            success_once = sum(ep_successes) / len(ep_successes)
            metrics["train/episode_return"] = mean_return
            metrics["train/success_once"] = success_once
            log_line += f" episode_return={mean_return:.4f} success_once={success_once:.2f}"

        if iteration % eval_interval == 0 or iteration == total_iterations:
            result = evaluate(agent, eval_env, n_episodes=DEFAULT_N_EVAL_EPISODES)
            # Headline metrics are the deterministic pass (the policy mean).
            # The stochastic pass scores the policy as actually trained; with
            # log_std pinned at its floor the two differ by ~6 points, and the
            # stochastic column is what train/success_once is comparable to.
            det, stoch = result.deterministic, result.stochastic
            metrics["eval/return"] = det.mean_return
            metrics["eval/length"] = det.mean_length
            metrics["eval/success_rate"] = det.success_rate
            # nan until the policy first succeeds; both backends skip nan points.
            metrics["eval/steps_to_success"] = det.mean_steps_to_success
            metrics["eval/success_rate_stoch"] = stoch.success_rate
            metrics["eval/return_stoch"] = stoch.mean_return
            metrics["eval/steps_to_success_stoch"] = stoch.mean_steps_to_success
            log_line += (
                f" eval_return={det.mean_return:.4f} "
                f"eval_length={det.mean_length:.2f} "
                f"eval_success_rate={det.success_rate:.2f} "
                f"eval_success_rate_stoch={stoch.success_rate:.2f} "
                f"eval_steps_to_success={det.mean_steps_to_success:.2f}"
            )

        # Wall-clock for this iteration covers rollout + update + eval.
        cumulative_wall_time += time.time() - iter_start

        # Logging must never be able to kill a multi-hour training run. On
        # 2026-08-31 an external process deleted this run directory mid-run;
        # TensorBoard's async writer raised FileNotFoundError, the exception
        # surfaced through add_scalar, and 2362 iterations of GPU time died with
        # it. Training is the expensive part -- a lost scalar is not.
        if writer is not None:
            try:
                for key, value in metrics.items():
                    writer.add_scalar(key, value, global_step)
                writer.add_scalar("time/wall_clock_s", cumulative_wall_time, global_step)
                writer.add_scalar("train/iteration", iteration, global_step)
            except Exception as exc:
                print(f"[warn] TensorBoard write failed ({type(exc).__name__}: {exc})")
                try:
                    writer.close()
                except Exception:
                    pass
                # One attempt to rebuild the run dir and the writer; if that
                # fails too, carry on without TensorBoard. W&B (--track) and
                # stdout both keep the metrics either way.
                try:
                    ensure_dir(run_dir)
                    writer = SummaryWriter(log_dir=run_dir)
                    print(f"[warn] TensorBoard writer re-created at {run_dir}")
                except Exception as exc2:
                    writer = None
                    print(f"[warn] TensorBoard disabled for the rest of this run ({exc2})")

        if args.track:
            try:
                wandb.log(
                    {
                        **metrics,
                        "env_step": global_step,
                        "wall_time_s": cumulative_wall_time,
                        "iteration": iteration,
                    }
                )
            except Exception as exc:
                print(f"[warn] wandb.log failed ({type(exc).__name__}: {exc})")

        print(log_line, flush=True)

        if iteration % save_interval == 0 or iteration == total_iterations:
            # Checkpoints are the one artefact that cannot be regenerated from
            # the stdout log, so re-create the directory if it went missing
            # rather than letting the save raise.
            try:
                ensure_dir(run_dir)
                agent.save(run_dir / f"iter_{iteration}.pt", iteration=iteration)
            except Exception as exc:
                print(f"[warn] checkpoint save failed ({type(exc).__name__}: {exc})")

    env.close()
    eval_env.close()
    if writer is not None:
        try:
            writer.close()
        except Exception:
            pass
    if args.track:
        wandb.finish()


if __name__ == "__main__":
    main()
