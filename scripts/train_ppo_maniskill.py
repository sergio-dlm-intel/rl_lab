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


def make_vec_env(config, num_envs, sim_backend):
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
        env, auto_reset=True, ignore_terminations=False, record_metrics=True
    )


def evaluate_policy(eval_env, agent, num_steps, seed=1000):
    """
    Run every eval env for one rollout of num_steps (= one full episode unless
    it succeeds early) and aggregate the metrics of all finished episodes.
    """
    returns = []
    lengths = []
    successes = []

    agent.eval_mode()
    with torch.inference_mode():
        obs, _ = eval_env.reset(seed=seed)
        for _ in range(num_steps):
            action = agent.predict_action(obs)
            obs, _, terminated, truncated, infos = eval_env.step(action)
            done = terminated | truncated
            if "final_info" in infos:
                episode = infos["final_info"]["episode"]
                returns.extend(episode["return"][done].tolist())
                lengths.extend(episode["episode_len"][done].tolist())
                successes.extend(episode["success_once"][done].float().tolist())
    agent.train_mode()

    if not returns:
        return 0.0, 0.0, 0.0
    n = len(returns)
    return sum(returns) / n, sum(lengths) / n, sum(successes) / n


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
    args = parser.parse_args()

    config = PPO_MANISKILL_PARAMETERS

    seed = config["seed"]
    num_envs = config["num_envs"]
    num_steps = config["num_steps"]
    total_iterations = config["total_iterations"]
    gamma = config["gamma"]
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
    eval_env = make_vec_env(config, config["num_eval_envs"], sim_backend)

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
        run_name = datetime.now().strftime("%y_%m_%d_%H_%M_%S_model")
        run_dir = ensure_dir(log_dir / run_name)

    writer = SummaryWriter(log_dir=run_dir)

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
                    # Bootstrap the value of the true next state for episodes
                    # cut off by the time limit (not for real terminations).
                    if truncated.any():
                        final_vals = agent.critic(infos["final_observation"][truncated])
                        buffer.set_final_values(truncated, final_vals)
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

        writer.add_scalar("train/step", global_step, iteration)
        writer.add_scalar("train/steps_per_second", sps, iteration)
        writer.add_scalar("train/learning_rate", agent.learning_rate, iteration)
        writer.add_scalar("train/global_action_std", agent.actor.action_std.mean().item(), iteration)
        writer.add_scalar("train/mean_kl", float(stats.mean_kl), iteration)
        writer.add_scalar("train/mean_surrogate_loss", stats.mean_surrogate_loss, iteration)
        writer.add_scalar("train/mean_value_loss", stats.mean_value_loss, iteration)
        writer.add_scalar("train/mean_entropy", stats.mean_entropy, iteration)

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
            writer.add_scalar("train/episode_return", mean_return, iteration)
            writer.add_scalar("train/success_once", success_once, iteration)
            log_line += f" episode_return={mean_return:.4f} success_once={success_once:.2f}"

        if iteration % eval_interval == 0 or iteration == total_iterations:
            eval_return, eval_length, eval_success = evaluate_policy(
                eval_env, agent, num_steps=num_steps
            )
            writer.add_scalar("eval/return", eval_return, iteration)
            writer.add_scalar("eval/length", eval_length, iteration)
            writer.add_scalar("eval/success_rate", eval_success, iteration)
            log_line += (
                f" eval_return={eval_return:.4f} "
                f"eval_length={eval_length:.2f} "
                f"eval_success_rate={eval_success:.2f}"
            )

        print(log_line)

        if iteration % save_interval == 0 or iteration == total_iterations:
            model_path = run_dir / f"iter_{iteration}.pt"
            agent.save(model_path, iteration=iteration)

    env.close()
    eval_env.close()
    writer.close()


if __name__ == "__main__":
    main()
