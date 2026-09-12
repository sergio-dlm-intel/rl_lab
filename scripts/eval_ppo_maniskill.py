"""
Evaluation script for PPO on ManiSkill's PickCubeSO100-v1 task.
Supports quantitative evaluation, GUI playback, and video recording.
"""

import sys
import time
import re
import argparse
from pathlib import Path

import numpy as np
import torch
import gymnasium as gym

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

import mani_skill.envs  # noqa: F401  (registers ManiSkill tasks with gym)
from mani_skill.utils.gym_utils import find_max_episode_steps_value
from mani_skill.utils.wrappers.flatten import FlattenActionSpaceWrapper
from mani_skill.utils.wrappers.record import RecordEpisode
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv

from src.ex3_ppo import PPOAgent
from src.ex3_ppo_config import PPO_MANISKILL_PARAMETERS
from rl.common import set_seed
from rl.evaluation import evaluate, DEFAULT_N_EVAL_EPISODES, EVAL_SEED_BASE


def find_latest_checkpoint(log_root: Path) -> Path:
    """
    Find the checkpoint from the most recently modified run directory,
    and within that run select the checkpoint with the largest iteration number.

    Expected structure:
        logs/ppo_maniskill/<run_name>/iter_<N>.pt
    """
    if not log_root.exists():
        raise FileNotFoundError(f"PPO log directory not found: {log_root}")

    run_dirs = [p for p in log_root.iterdir() if p.is_dir() and p.name != "videos"]
    if not run_dirs:
        raise FileNotFoundError(f"No PPO run directories found under: {log_root}")

    run_dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)

    def iter_num(path: Path) -> int:
        match = re.fullmatch(r"iter_(\d+)\.pt", path.name)
        return int(match.group(1)) if match else -1

    for run_dir in run_dirs:
        checkpoints = [
            p for p in run_dir.glob("iter_*.pt")
            if p.is_file() and iter_num(p) >= 0
        ]
        if checkpoints:
            checkpoints.sort(key=iter_num)
            return checkpoints[-1]

    raise FileNotFoundError(
        f"No PPO checkpoints found under: {log_root}\n"
        f"Expected files like: logs/ppo_maniskill/<run_name>/iter_<N>.pt"
    )


def evaluate_policy(env, agent, num_episodes, seed_base=1000, real_time=False, render=False):
    returns = []
    lengths = []
    successes = []

    with torch.inference_mode():
        for episode in range(num_episodes):
            obs, _ = env.reset(seed=seed_base + episode)
            done = False
            episode_return = 0.0
            episode_length = 0
            episode_success = False

            while not done:
                action = agent.predict_action(obs)
                obs, reward, terminated, truncated, infos = env.step(action)
                episode_return += float(reward[0])
                episode_length += 1
                done = bool((terminated | truncated)[0])
                if "episode" in infos:
                    episode_success = bool(infos["episode"]["success_once"][0])

                if render:
                    env.render()
                if real_time:
                    time.sleep(env.unwrapped.control_timestep)

            returns.append(episode_return)
            lengths.append(episode_length)
            successes.append(float(episode_success))

            print(
                f"Eval Episode {episode + 1:02d} | "
                f"Return: {episode_return:.3f} | "
                f"Length: {episode_length} | "
                f"Success: {episode_success}"
            )

    return returns, lengths, successes


def build_agent(config, obs_dim, act_dim, device, model_path):
    agent = PPOAgent(
        obs_dim=obs_dim,
        act_dim=act_dim,
        hidden_sizes=config["hidden_sizes"],
        n_steps=config["num_steps"] * config["num_envs"],
        mini_batch_size=config["mini_batch_size"],
        n_epochs=config["n_epochs"],
        gamma=config["gamma"],
        gae_lambda=config["gae_lambda"],
        surrogate_loss_coeff=config["surrogate_loss_coeff"],
        value_loss_coeff=config["value_loss_coeff"],
        entropy_coeff=config["entropy_coeff"],
        clip_ratio=config["clip_ratio"],
        learning_rate=config["learning_rate"],
        target_kl=config["target_kl"],
        max_grad_norm=config["max_grad_norm"],
        device=device,
    )
    agent.load(str(model_path))
    agent.eval_mode()
    return agent


def run_quantitative(config, model_path, device, num_episodes):
    """Score a checkpoint with the frozen protocol (parallel envs, fixed seeds)."""
    sim_backend = "physx_cuda" if device.type == "cuda" else "physx_cpu"
    env = gym.make(
        config["env_id"],
        num_envs=config["num_eval_envs"],
        obs_mode=config["obs_mode"],
        control_mode=config["control_mode"],
        reward_mode=config["reward_mode"],
        sim_backend=sim_backend,
    )
    if isinstance(env.action_space, gym.spaces.Dict):
        env = FlattenActionSpaceWrapper(env)
    env = ManiSkillVectorEnv(
        env, auto_reset=True, ignore_terminations=False, record_metrics=True
    )

    obs_dim = env.single_observation_space.shape[0]
    act_dim = env.single_action_space.shape[0]
    agent = build_agent(config, obs_dim, act_dim, device, model_path)
    print(f"Loaded checkpoint from: {model_path}")

    result = evaluate(agent, env, n_episodes=num_episodes, seed_base=EVAL_SEED_BASE)
    env.close()

    print("\n===== Evaluation Summary (frozen protocol) =====")
    print(f"Episodes per mode    : {result.n_episodes}  (seed_base={EVAL_SEED_BASE})")
    print(f"{'':22}{'deterministic':>16}{'stochastic':>16}")
    print(f"{'':22}{'(policy mean)':>16}{'(as trained)':>16}")

    det, stoch = result.deterministic, result.stochastic

    def row(label, fmt, a, b):
        print(f"{label:<22}{format(a, fmt):>16}{format(b, fmt):>16}")

    row("Success rate", ".3f", det.success_rate, stoch.success_rate)
    row("  successes", "d", det.n_success, stoch.n_success)
    row("Mean return", ".3f", det.mean_return, stoch.mean_return)
    row("  std", ".3f", float(det.returns.std()), float(stoch.returns.std()))
    row("Median return", ".3f", float(np.median(det.returns)), float(np.median(stoch.returns)))
    row("Min return", ".3f", float(det.returns.min()), float(stoch.returns.min()))
    row("Max return", ".3f", float(det.returns.max()), float(stoch.returns.max()))
    row("Mean episode length", ".2f", det.mean_length, stoch.mean_length)
    row("Steps-to-success", ".2f", det.mean_steps_to_success, stoch.mean_steps_to_success)
    print("\nHeadline = deterministic. Steps-to-success is over successful episodes only.")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate or play a trained PPO policy on ManiSkill PickCubeSO100-v1."
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help=(
            "Path to the trained PPO checkpoint. "
            "If omitted, automatically loads the largest-iteration checkpoint "
            "from the most recently trained run under logs/ppo_maniskill/<run_name>/."
        ),
    )
    parser.add_argument(
        "--num_eval_episodes",
        type=int,
        default=DEFAULT_N_EVAL_EPISODES,
        help=(
            "Number of evaluation episodes for the quantitative summary "
            "(frozen protocol default). Ignored in --play / --record_video mode."
        ),
    )
    parser.add_argument(
        "--play",
        action="store_true",
        help="Open the SAPIEN viewer and play the learned policy.",
    )
    parser.add_argument(
        "--record_video",
        action="store_true",
        help="Record videos of the evaluation episodes. Saved under logs/ppo_maniskill/videos.",
    )
    parser.add_argument(
        "--num_video_episodes",
        type=int,
        default=1,
        help="Number of leading evaluation episodes to record when --record_video is set.",
    )
    args = parser.parse_args()

    if args.play and args.record_video:
        raise ValueError("--play and --record_video cannot be used at the same time.")

    config = PPO_MANISKILL_PARAMETERS
    set_seed(config["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU name: {torch.cuda.get_device_name(0)}")

    log_dir = ROOT_DIR / "logs" / "ppo_maniskill"
    if args.model_path is None:
        model_path = find_latest_checkpoint(log_dir)
        print(f"Auto-selected latest checkpoint: {model_path}")
    else:
        model_path = Path(args.model_path).expanduser().resolve()
        if not model_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {model_path}")

    # Quantitative scoring uses the frozen protocol (parallel envs, fixed eval
    # seeds) shared with training. --play / --record_video keep the single-env
    # sequential path below for viewer/video playback.
    if not args.play and not args.record_video:
        run_quantitative(config, model_path, device, args.num_eval_episodes)
        return

    if args.play:
        render_mode = "human"
    else:
        render_mode = "rgb_array"

    env = gym.make(
        config["env_id"],
        num_envs=1,
        obs_mode=config["obs_mode"],
        control_mode=config["control_mode"],
        reward_mode=config["reward_mode"],
        render_mode=render_mode,
        sim_backend="physx_cuda" if device.type == "cuda" else "physx_cpu",
    )
    if isinstance(env.action_space, gym.spaces.Dict):
        env = FlattenActionSpaceWrapper(env)

    if args.record_video:
        video_dir = ROOT_DIR / "logs" / "ppo_maniskill" / "videos"
        # The trigger receives the number of elapsed env steps, so translate
        # the requested number of episodes into a step budget. The +1 keeps the
        # trigger true at the reset that flushes the last recorded episode,
        # which would otherwise be discarded.
        max_episode_steps = find_max_episode_steps_value(env)
        record_step_budget = args.num_video_episodes * max_episode_steps + 1
        env = RecordEpisode(
            env,
            output_dir=str(video_dir),
            save_trajectory=False,
            save_video_trigger=lambda step: step < record_step_budget,
            video_fps=30,
        )
        print(f"Videos will be saved to: {video_dir}")

    env = ManiSkillVectorEnv(env, auto_reset=False, record_metrics=True)

    obs_dim = env.single_observation_space.shape[0]
    act_dim = env.single_action_space.shape[0]

    if args.play:
        print("Play mode enabled: opening SAPIEN viewer...")

    agent = PPOAgent(
        obs_dim=obs_dim,
        act_dim=act_dim,
        hidden_sizes=config["hidden_sizes"],
        n_steps=config["num_steps"] * config["num_envs"],
        mini_batch_size=config["mini_batch_size"],
        n_epochs=config["n_epochs"],
        gamma=config["gamma"],
        gae_lambda=config["gae_lambda"],
        surrogate_loss_coeff=config["surrogate_loss_coeff"],
        value_loss_coeff=config["value_loss_coeff"],
        entropy_coeff=config["entropy_coeff"],
        clip_ratio=config["clip_ratio"],
        learning_rate=config["learning_rate"],
        target_kl=config["target_kl"],
        max_grad_norm=config["max_grad_norm"],
        device=device,
    )

    agent.load(str(model_path))
    agent.eval_mode()
    print(f"Loaded checkpoint from: {model_path}")

    try:
        returns, lengths, successes = evaluate_policy(
            env=env,
            agent=agent,
            num_episodes=args.num_eval_episodes,
            real_time=args.play,
            render=args.play,
        )
    except KeyboardInterrupt:
        print("\n[Eval] Interrupted by user, shutting down viewer cleanly...")
        env.close()
        sys.exit(0)

    env.close()

    returns_np = np.array(returns, dtype=np.float32)
    lengths_np = np.array(lengths, dtype=np.int32)

    print("\n===== Evaluation Summary =====")
    print(f"Number of episodes   : {len(returns)}")
    print(f"Mean return          : {returns_np.mean():.3f}")
    print(f"Std return           : {returns_np.std():.3f}")
    print(f"Min return           : {returns_np.min():.3f}")
    print(f"Max return           : {returns_np.max():.3f}")
    print(f"Median return        : {float(np.median(returns_np)):.3f}")
    print(f"Mean length          : {lengths_np.mean():.2f}")
    print(f"Success rate         : {float(np.mean(successes)):.2f}")


if __name__ == "__main__":
    main()
