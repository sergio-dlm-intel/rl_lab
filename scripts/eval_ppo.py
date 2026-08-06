"""
Evaluation script for PPO on the SO100 position tracking task.
Supports quantitative evaluation and GUI playback.
"""

import sys
import os
from pathlib import Path
import argparse
import time
import re
import numpy as np
import torch
import gymnasium as gym

# MuJoCo picks its offscreen GL backend from MUJOCO_GL at import time, so this
# must run before `mujoco` is imported (via the envs import below). Default to
# EGL when there's no X11 display, so --record_video works out of the box in
# headless/SSH sessions. This does not affect --play, which uses glfw directly.
if "MUJOCO_GL" not in os.environ and not os.environ.get("DISPLAY"):
    os.environ["MUJOCO_GL"] = "egl"

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

from envs.so100_rl_env import SO100RLEnv
from src.ex3_ppo import PPOAgent
from src.ex3_ppo_config import PPO_PARAMETERS
from rl.common import set_seed


def find_latest_checkpoint(log_root: Path) -> Path:
    """
    Find the checkpoint from the most recently modified PPO run directory,
    and within that run select the checkpoint with the largest iteration number.

    Expected structure:
        logs/ppo/<run_name>/iter_<N>.pt
    """
    if not log_root.exists():
        raise FileNotFoundError(f"PPO log directory not found: {log_root}")

    run_dirs = [p for p in log_root.iterdir() if p.is_dir() and p.name != "eval"]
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
        f"Expected files like: logs/ppo/<run_name>/iter_<N>.pt"
    )


def evaluate_policy(env, agent, num_episodes, real_time=False):
    returns = []
    lengths = []
    ee_to_obj_dists = []
    obj_to_goal_dists = []

    for episode in range(num_episodes):
        obs, _ = env.reset()
        done = False
        episode_return = 0.0
        episode_length = 0
        ep_ee_to_obj = []
        ep_obj_to_goal = []

        while not done:
            with torch.inference_mode():
                obs_tensor = torch.as_tensor(
                    obs, dtype=torch.float32, device=agent.device
                ).unsqueeze(0)
                action = agent.predict_action(obs_tensor)
                action = action.cpu().numpy().squeeze(0)
                next_obs, reward, terminated, truncated, info = env.step(action)

            obs = next_obs
            episode_return += reward
            episode_length += 1
            ep_ee_to_obj.append(float(info.get("ee_to_obj_dist", 0.0)))
            ep_obj_to_goal.append(float(info.get("obj_to_goal_dist", 0.0)))
            done = terminated or truncated

            if real_time:
                time.sleep(env.ctrl_timestep)

        mean_ee_to_obj = float(np.mean(ep_ee_to_obj)) if ep_ee_to_obj else 0.0
        mean_obj_to_goal = float(np.mean(ep_obj_to_goal)) if ep_obj_to_goal else 0.0

        returns.append(float(episode_return))
        lengths.append(int(episode_length))
        ee_to_obj_dists.append(mean_ee_to_obj)
        obj_to_goal_dists.append(mean_obj_to_goal)

        print(
            f"Eval Episode {episode + 1:02d} | "
            f"Return: {episode_return:.3f} | "
            f"Length: {episode_length} | "
            f"EE-to-Obj: {mean_ee_to_obj:.4f} | "
            f"Obj-to-Goal: {mean_obj_to_goal:.4f}"
        )

    return returns, lengths, ee_to_obj_dists, obj_to_goal_dists


def summarize_metrics(returns, lengths, ee_to_obj_dists, obj_to_goal_dists):
    returns_np = np.array(returns, dtype=np.float32)
    lengths_np = np.array(lengths, dtype=np.int32)
    ee_to_obj_np = np.array(ee_to_obj_dists, dtype=np.float32)
    obj_to_goal_np = np.array(obj_to_goal_dists, dtype=np.float32)

    metrics = {
        "num_episodes": int(len(returns)),
        "mean_return": float(np.mean(returns_np)),
        "std_return": float(np.std(returns_np)),
        "min_return": float(np.min(returns_np)),
        "max_return": float(np.max(returns_np)),
        "median_return": float(np.median(returns_np)),
        "mean_length": float(np.mean(lengths_np)),
        "std_length": float(np.std(lengths_np)),
        "min_length": int(np.min(lengths_np)),
        "max_length": int(np.max(lengths_np)),
        "mean_ee_to_obj": float(np.mean(ee_to_obj_np)),
        "std_ee_to_obj": float(np.std(ee_to_obj_np)),
        "min_ee_to_obj": float(np.min(ee_to_obj_np)),
        "max_ee_to_obj": float(np.max(ee_to_obj_np)),
        "mean_obj_to_goal": float(np.mean(obj_to_goal_np)),
        "std_obj_to_goal": float(np.std(obj_to_goal_np)),
        "min_obj_to_goal": float(np.min(obj_to_goal_np)),
        "max_obj_to_goal": float(np.max(obj_to_goal_np)),
        "returns": returns,
        "lengths": lengths,
        "ee_to_obj_dists": ee_to_obj_dists,
        "obj_to_goal_dists": obj_to_goal_dists,
    }
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate or play a trained PPO policy on the SO100 tracking task."
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help=(
            "Path to the trained PPO checkpoint. "
            "If omitted, automatically loads the largest-iteration checkpoint "
            "from the most recently trained run under logs/ppo/<run_name>/."
        ),
    )
    parser.add_argument(
        "--num_eval_episodes",
        type=int,
        default=20,
        help="Number of evaluation episodes.",
    )
    parser.add_argument(
        "--play",
        action="store_true",
        help="Open a GUI window and play the learned policy.",
    )
    parser.add_argument(
        "--record_video",
        action="store_true",
        help=(
            "Record a video of the evaluation episodes (useful in headless "
            "environments and for debugging). Saved under logs/ppo/videos."
        ),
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

    config = PPO_PARAMETERS
    seed = config["seed"]
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU name: {torch.cuda.get_device_name(0)}")

    log_dir = ROOT_DIR / "logs" / "ppo"
    if args.model_path is None:
        model_path = find_latest_checkpoint(log_dir)
        print(f"Auto-selected latest checkpoint: {model_path}")
    else:
        model_path = Path(args.model_path).expanduser().resolve()
        if not model_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {model_path}")

    xml_path = (ROOT_DIR / "assets" / "mujoco" / "so100_pos_ctrl.xml").resolve()
    if args.play:
        render_mode = "human"
    elif args.record_video:
        render_mode = "rgb_array"
    else:
        render_mode = None

    env = SO100RLEnv(xml_path=xml_path, render_mode=render_mode)
    state_dim = env.state_dim
    action_dim = env.action_dim

    if args.record_video:
        video_dir = ROOT_DIR / "logs" / "ppo" / "videos"
        video_dir.mkdir(parents=True, exist_ok=True)

        env = gym.wrappers.RecordVideo(
            env,
            video_folder=str(video_dir),
            episode_trigger=lambda episode_id: episode_id < args.num_video_episodes,
            name_prefix="ppo_so100_eval",
        )
        print(f"Video will be saved to: {video_dir}")

    if args.play:
        print("Play mode enabled: opening GUI window...")

    agent = PPOAgent(
        obs_dim=state_dim,
        act_dim=action_dim,
        hidden_sizes=config["hidden_sizes"],
        n_steps=config["n_steps"],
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
        returns, lengths, ee_to_obj_dists, obj_to_goal_dists = evaluate_policy(
            env=env,
            agent=agent,
            num_episodes=args.num_eval_episodes,
            real_time=args.play,
        )
    except KeyboardInterrupt:
        print("\n[Eval] Interrupted by user, shutting down viewer cleanly...")
        env.close()
        sys.exit(0)

    env.close()

    metrics = summarize_metrics(
        returns=returns,
        lengths=lengths,
        ee_to_obj_dists=ee_to_obj_dists,
        obj_to_goal_dists=obj_to_goal_dists,
    )

    print("\n===== Evaluation Summary =====")
    print(f"Number of episodes   : {metrics['num_episodes']}")
    print(f"Mean return          : {metrics['mean_return']:.3f}")
    print(f"Std return           : {metrics['std_return']:.3f}")
    print(f"Min return           : {metrics['min_return']:.3f}")
    print(f"Max return           : {metrics['max_return']:.3f}")
    print(f"Median return        : {metrics['median_return']:.3f}")
    print(f"Mean length          : {metrics['mean_length']:.2f}")
    print(f"Std length           : {metrics['std_length']:.2f}")
    print(f"Mean EE-to-Obj dist  : {metrics['mean_ee_to_obj']:.4f}")
    print(f"Std EE-to-Obj dist   : {metrics['std_ee_to_obj']:.4f}")
    print(f"Min EE-to-Obj dist   : {metrics['min_ee_to_obj']:.4f}")
    print(f"Max EE-to-Obj dist   : {metrics['max_ee_to_obj']:.4f}")
    print(f"Mean Obj-to-Goal dist: {metrics['mean_obj_to_goal']:.4f}")
    print(f"Std Obj-to-Goal dist : {metrics['std_obj_to_goal']:.4f}")
    print(f"Min Obj-to-Goal dist : {metrics['min_obj_to_goal']:.4f}")
    print(f"Max Obj-to-Goal dist : {metrics['max_obj_to_goal']:.4f}")


if __name__ == "__main__":
    main()