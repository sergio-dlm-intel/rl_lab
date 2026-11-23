"""
Score a Genesis Franka checkpoint (PickCube or drill pick-and-place) with the frozen protocol
(rl.evaluation.evaluate), and optionally film one deterministic episode per env as a mosaic.

    python scripts/eval_ppo_genesis.py --model_path logs/ppo_genesis/<run>/iter_2500.pt
    python scripts/eval_ppo_genesis.py --model_path ... --repeats 5        # noise floor
    python scripts/eval_ppo_genesis.py --model_path ... --video out.mp4    # 4x4 mosaic, 20 fps
    python scripts/eval_ppo_genesis.py --task drill --reach surface --model_path logs/ppo_genesis_drill/<run>/iter_1000.pt
"""

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

from scripts.train_ppo_genesis import CONFIGS, build_agent, make_env  # noqa: E402  (sets up genesis first)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from genesis.utils.video_encoder import VideoEncoder  # noqa: E402

from rl.evaluation import DEFAULT_N_EVAL_EPISODES, EVAL_SEED_BASE, evaluate  # noqa: E402


def print_summary(result):
    det, stoch = result.deterministic, result.stochastic
    print(f"Episodes per mode    : {result.n_episodes}  (seed_base={EVAL_SEED_BASE})")
    print(f"{'':22}{'deterministic':>16}{'stochastic':>16}")

    def row(label, fmt, a, b):
        print(f"{label:<22}{format(a, fmt):>16}{format(b, fmt):>16}")

    row("Success rate", ".3f", det.success_rate, stoch.success_rate)
    row("  successes", "d", det.n_success, stoch.n_success)
    row("Mean return", ".3f", det.mean_return, stoch.mean_return)
    row("Mean episode length", ".2f", det.mean_length, stoch.mean_length)
    row("Steps-to-success", ".2f", det.mean_steps_to_success, stoch.mean_steps_to_success)


def record_mosaic(agent, env, path, n_envs, cols, seed):
    """One full episode per env with the policy mean; the label turns green once the env has succeeded."""
    obs, _ = env.reset(seed=seed)
    video = VideoEncoder(str(path), round(1 / env.control_timestep))
    success_once = torch.zeros(n_envs, dtype=torch.bool, device=env.device)
    with torch.inference_mode():
        for t in range(env.max_episode_steps):
            obs, _, _, _, info = env.step(agent.predict_action(obs))
            info = info.get("final_info", info)
            success_once |= info["success"]
            rgb = env.render()
            tiles = []
            for e in range(n_envs):
                tile = np.ascontiguousarray(rgb[e])
                color = (80, 255, 80) if success_once[e] else (255, 255, 255)
                label = f"env {e}  t={t + 1}" + ("  grasped" if info["is_grasped"][e] else "")
                cv2.putText(tile, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
                tiles.append(tile)
            tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
            rows = [np.concatenate(tiles[i : i + cols], 1) for i in range(0, len(tiles), cols)]
            video.write(np.concatenate(rows, 0))
    video.close()
    print(f"video: {path}  ({int(success_once.sum())}/{n_envs} envs succeeded)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=("cube", "drill"), default="cube")
    parser.add_argument("--reach", choices=("surface", "grasp"), default="surface", help="drill reward variant (scores only)")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--num_eval_episodes", type=int, default=DEFAULT_N_EVAL_EPISODES)
    parser.add_argument("--repeats", type=int, default=1, help="repeat the protocol to measure its noise floor")
    parser.add_argument("--video", default=None, help="write a mosaic mp4 of one episode per env here")
    parser.add_argument("--video_envs", type=int, default=16)
    parser.add_argument("--video_cols", type=int, default=4)
    parser.add_argument("--video_res", type=int, nargs=2, default=(320, 240))
    parser.add_argument("--video_seed", type=int, default=EVAL_SEED_BASE)
    parser.add_argument("--skip_eval", action="store_true", help="only record the video")
    args = parser.parse_args()

    device = torch.device("cuda")
    model_path = Path(args.model_path).expanduser().resolve()
    config = CONFIGS[args.task]
    agent = None

    def load_agent(env):
        a = build_agent(config, env.single_observation_space.shape[0], env.single_action_space.shape[0], device)
        a.load(str(model_path))
        return a

    if not args.skip_eval:
        env = make_env(args.task, config["num_eval_envs"], False, args.reach)
        agent = load_agent(env)
        print(f"Loaded checkpoint from: {model_path}\n")
        results = [evaluate(agent, env, n_episodes=args.num_eval_episodes) for _ in range(args.repeats)]
        print_summary(results[0])
        if args.repeats > 1:
            det = [r.deterministic.success_rate for r in results]
            sto = [r.stochastic.success_rate for r in results]
            identical = all(
                np.array_equal(results[0].deterministic.returns, r.deterministic.returns)
                and np.array_equal(results[0].stochastic.returns, r.stochastic.returns)
                for r in results[1:]
            )
            print(f"\nrepeats: det {det}  stoch {sto}  per-episode returns bit-identical: {identical}")

    if args.video:
        video_env = make_env(args.task, args.video_envs, True, args.reach, render_res=tuple(args.video_res))
        if agent is None:
            agent = load_agent(video_env)
        agent.eval_mode()
        record_mosaic(agent, video_env, Path(args.video), args.video_envs, args.video_cols, args.video_seed)


if __name__ == "__main__":
    main()
