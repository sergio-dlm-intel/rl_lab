"""
Run policy iteration or value iteration on a custom maze.

Usage examples:
    python scripts/run_maze.py --maze snake
    python scripts/run_maze.py --maze labyrinth --algo value --slip_chance 0.1
    python scripts/run_maze.py --maze gauntlet --algo policy --slip_chance 0.2

Available mazes: snake, bottleneck, trap_island, labyrinth, gauntlet
"""
import sys
from pathlib import Path
import argparse
import time

sys.path.append(str(Path(__file__).resolve().parents[1]))

from envs.maze_env import MazeEnv, MAZES
from exercises.ex1_mdp import PolicyIteration, ValueIteration
from scripts.ex1_plot import plot_value_function, plot_policy, show_plots


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--maze", choices=list(MAZES.keys()), default="labyrinth",
                        help="Which maze to solve.")
    parser.add_argument("--algo", choices=["policy", "value"], default="policy",
                        help="Algorithm: policy iteration or value iteration.")
    parser.add_argument("--slip_chance", type=float, default=0.0,
                        help="Stochastic slip probability.")
    parser.add_argument("--gamma", type=float, default=0.99,
                        help="Discount factor (default 0.99 for longer mazes).")
    parser.add_argument("--theta", type=float, default=1e-4,
                        help="Convergence threshold.")
    return parser.parse_args()


def main():
    args = parse_args()

    layout = MAZES[args.maze]
    env = MazeEnv(layout, slip_chance=args.slip_chance)

    print(f"Maze: {args.maze}  ({env.nrow}×{env.ncol})  "
          f"states={env.n_states}  walls={len(env.wall_states)}  "
          f"traps={len(env.trap_states)}  slip={args.slip_chance}")

    # Print ASCII preview
    for r, row in enumerate(layout):
        print(row)
    print()

    t0 = time.time()
    if args.algo == "policy":
        agent = PolicyIteration(env, theta=args.theta, gamma=args.gamma)
        value_fn, policy = agent.policy_iteration()
        algo_label = "Policy Iteration"
    else:
        agent = ValueIteration(env, theta=args.theta, gamma=args.gamma)
        value_fn, policy = agent.value_iteration()
        algo_label = "Value Iteration"

    elapsed = time.time() - t0
    print(f"{algo_label} converged in {elapsed:.3f}s")

    project_root = Path(__file__).resolve().parents[1]
    log_dir = project_root / "logs" / "mazes"
    log_dir.mkdir(parents=True, exist_ok=True)

    slip_str = f"{args.slip_chance:.2f}".rstrip("0").rstrip(".")
    tag = f"{args.maze}_{args.algo}_slip{slip_str}"

    plot_value_function(
        env, value_fn,
        title=f"{algo_label} — {args.maze} (slip={slip_str}): State Values",
        save_path=log_dir / f"{tag}_values.png",
    )
    plot_policy(
        env, policy,
        title=f"{algo_label} — {args.maze} (slip={slip_str}): Optimal Policy",
        save_path=log_dir / f"{tag}_policy.png",
    )

    show_plots()


if __name__ == "__main__":
    main()
