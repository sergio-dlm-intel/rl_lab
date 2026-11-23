"""
PPO on the Genesis Franka tasks: PickCube (envs/genesis_pick_cube.py, step 2) and drill pick-and-place
(envs/genesis_place_drill.py, stage S1) of docs/2026-10-06_superquadric-grasping-plan.md.

Same loop, agent, buffer, logging and frozen evaluation as scripts/train_ppo_maniskill.py; only the
env changes. The train env ignores terminations (success keeps paying, see make_vec_env in
train_ppo_maniskill.py); the eval env terminates on success, as the protocol requires.

    python scripts/train_ppo_genesis.py                                   # cube
    python scripts/train_ppo_genesis.py --task drill --reach surface      # drill, S1
"""

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

from envs.genesis_pick_cube import FrankaPickCubeEnv  # noqa: E402  (sets up genesis before torch users)
from envs.genesis_place_drill import FrankaPlaceDrillEnv  # noqa: E402

import torch  # noqa: E402
from torch.utils.tensorboard import SummaryWriter  # noqa: E402

from rl.buffers import VecRolloutBuffer  # noqa: E402
from rl.common import ensure_dir, set_seed  # noqa: E402
from rl.evaluation import DEFAULT_N_EVAL_EPISODES, evaluate  # noqa: E402
from src.ex3_ppo import PPOAgent  # noqa: E402
from src.ex3_ppo_config import PPO_GENESIS_DRILL_PARAMETERS, PPO_GENESIS_FRANKA_PARAMETERS  # noqa: E402

LOG_DIRS = {"cube": ROOT_DIR / "logs" / "ppo_genesis", "drill": ROOT_DIR / "logs" / "ppo_genesis_drill"}
CONFIGS = {"cube": PPO_GENESIS_FRANKA_PARAMETERS, "drill": PPO_GENESIS_DRILL_PARAMETERS}


def make_env(task, num_envs, ignore_terminations, reach="surface", render_res=None):
    if task == "cube":
        return FrankaPickCubeEnv(num_envs, ignore_terminations=ignore_terminations, render_res=render_res)
    return FrankaPlaceDrillEnv(num_envs, ignore_terminations=ignore_terminations, render_res=render_res, reach=reach)


def build_agent(config, obs_dim, act_dim, device, gamma=None):
    return PPOAgent(
        obs_dim=obs_dim,
        act_dim=act_dim,
        hidden_sizes=config["hidden_sizes"],
        n_steps=config["num_steps"] * config["num_envs"],
        mini_batch_size=config["mini_batch_size"],
        n_epochs=config["n_epochs"],
        gamma=config["gamma"] if gamma is None else gamma,
        gae_lambda=config["gae_lambda"],
        surrogate_loss_coeff=config["surrogate_loss_coeff"],
        value_loss_coeff=config["value_loss_coeff"],
        entropy_coeff=config["entropy_coeff"],
        clip_ratio=config["clip_ratio"],
        learning_rate=config["learning_rate"],
        target_kl=config["target_kl"],
        max_grad_norm=config["max_grad_norm"],
        min_lr=config["min_lr"],
        max_lr=config["max_lr"],
        device=device,
        token_spec=config.get("token_spec"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=("cube", "drill"), default="cube")
    parser.add_argument("--reach", choices=("surface", "grasp"), default="surface",
                        help="drill reach reward: TCP to the nearest superquadric surface, or to the nearest feasible grasp")
    parser.add_argument("--resume", default=None, metavar="CHECKPOINT", help="continue from this checkpoint, in its run dir")
    parser.add_argument("--seed", type=int, default=None, help="overrides the config; embedded in the run dir name")
    parser.add_argument("--total_iterations", type=int, default=None)
    parser.add_argument("--gamma", type=float, default=None, help="overrides the config; embedded in the run dir name")
    parser.add_argument("--num_envs", type=int, default=None, help="overrides the config (smoke tests)")
    parser.add_argument("--track", action="store_true", help="also log to Weights & Biases")
    parser.add_argument("--wandb_project", type=str, default="visual-grasping")
    parser.add_argument("--wandb_entity", type=str, default=None)
    parser.add_argument("--wandb_group", type=str, default=None, help="same group for the seeds of one experiment")
    args = parser.parse_args()

    config = dict(CONFIGS[args.task])
    for key in ("seed", "total_iterations", "gamma", "num_envs"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    if args.task == "drill":
        config["reach"] = args.reach
    seed, num_envs, num_steps = config["seed"], config["num_envs"], config["num_steps"]
    total_iterations, gamma = config["total_iterations"], config["gamma"]

    set_seed(seed)
    device = torch.device("cuda")
    print(f"Using device: cuda ({torch.cuda.get_device_name(0)})")

    env = make_env(args.task, num_envs, True, args.reach)
    eval_env = make_env(args.task, config["num_eval_envs"], False, args.reach)
    obs_dim = env.single_observation_space.shape[0]
    act_dim = env.single_action_space.shape[0]
    print(f"env={config['env_id']} num_envs={num_envs} obs_dim={obs_dim} act_dim={act_dim}")

    agent = build_agent(config, obs_dim, act_dim, device, gamma)
    buffer = VecRolloutBuffer(
        obs_dim=obs_dim,
        act_dim=act_dim,
        num_steps=num_steps,
        num_envs=num_envs,
        gamma=gamma,
        gae_lambda=config["gae_lambda"],
        device=device,
    )

    start_iteration = 0
    if args.resume is not None:
        checkpoint_path = Path(args.resume).expanduser().resolve()
        start_iteration = agent.load(str(checkpoint_path))
        set_seed(seed + start_iteration)
        run_dir = checkpoint_path.parent
        print(f"Resuming from {checkpoint_path} at iteration {start_iteration}")
    else:
        run_name = datetime.now().strftime("%y_%m_%d_%H_%M_%S") + ("_franka" if args.task == "cube" else f"_drill_reach-{args.reach}")
        run_dir = ensure_dir(LOG_DIRS[args.task] / f"{run_name}_seed{seed}_gamma{gamma:g}")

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
            config=config,
            dir=str(run_dir),
        )
        wandb.define_metric("env_step")
        wandb.define_metric("wall_time_s")
        wandb.define_metric("*", step_metric="env_step")

    cumulative_wall_time = 0.0
    obs, _ = env.reset(seed=seed + start_iteration)

    for it in range(start_iteration, total_iterations):
        agent.train_mode()
        iter_start = time.time()
        ep_returns, ep_successes = [], []
        ep_stages = {"lifted_once": [], "set_down": []}
        n_sim_errors = 0

        with torch.inference_mode():
            for _ in range(num_steps):
                action_raw, action_env, value, logp, mu, std = agent.select_action(obs)
                next_obs, reward, terminated, truncated, infos = env.step(action_env)
                n_sim_errors += int(infos["final_info"]["sim_error"].sum()) if "final_info" in infos else 0
                done = terminated | truncated
                buffer.store(obs=obs, act=action_raw, rew=reward, done=done, val=value, logp=logp, mu=mu, std=std)
                if "final_observation" in infos:
                    buffer.set_final_values(done, agent.critic(infos["final_observation"][done]))
                    episode = infos["final_info"]["episode"]
                    ep_returns.extend(episode["return"][done].tolist())
                    ep_successes.extend(episode["success_once"][done].float().tolist())
                    for key, values in ep_stages.items():
                        if key in infos["final_info"]:
                            values.extend(infos["final_info"][key][done].float().tolist())
                obs = next_obs

        with torch.no_grad():
            buffer.compute_returns(agent.critic(obs).view(-1))
        stats = agent.update(buffer.get(device=device))
        iteration = it + 1
        global_step = num_steps * num_envs * iteration
        sps = int(num_steps * num_envs / (time.time() - iter_start))

        metrics = {
            "train/steps_per_second": sps,
            "train/learning_rate": agent.learning_rate,
            "train/global_action_std": agent.actor.action_std.mean().item(),
            "train/mean_kl": float(stats.mean_kl),
            "train/mean_surrogate_loss": stats.mean_surrogate_loss,
            "train/mean_value_loss": stats.mean_value_loss,
            "train/mean_entropy": stats.mean_entropy,
            "train/grad_norm_actor": stats.mean_grad_norm_actor,
            "train/grad_norm_critic": stats.mean_grad_norm_critic,
        }
        log_line = (
            f"[PPO-Genesis] iteration={iteration}/{total_iterations} step={global_step} sps={sps} "
            f"mean_kl={stats.mean_kl:.4f} mean_value_loss={stats.mean_value_loss:.4f}"
        )
        if ep_returns:
            metrics["train/episode_return"] = sum(ep_returns) / len(ep_returns)
            metrics["train/success_once"] = sum(ep_successes) / len(ep_successes)
            log_line += (
                f" episode_return={metrics['train/episode_return']:.4f}"
                f" success_once={metrics['train/success_once']:.2f}"
            )
            for key, values in ep_stages.items():
                if values:
                    metrics[f"train/{key}"] = sum(values) / len(values)
                    log_line += f" {key}={metrics[f'train/{key}']:.2f}"
        metrics["train/sim_errors"] = n_sim_errors
        if n_sim_errors:
            log_line += f" sim_errors={n_sim_errors}"

        if iteration % config["eval_interval"] == 0 or iteration == total_iterations:
            result = evaluate(agent, eval_env, n_episodes=DEFAULT_N_EVAL_EPISODES)
            det, stoch = result.deterministic, result.stochastic
            metrics.update(
                {
                    "eval/return": det.mean_return,
                    "eval/length": det.mean_length,
                    "eval/success_rate": det.success_rate,
                    "eval/steps_to_success": det.mean_steps_to_success,
                    "eval/success_rate_stoch": stoch.success_rate,
                    "eval/return_stoch": stoch.mean_return,
                    "eval/steps_to_success_stoch": stoch.mean_steps_to_success,
                }
            )
            log_line += (
                f" eval_success_rate={det.success_rate:.3f} eval_success_rate_stoch={stoch.success_rate:.3f}"
                f" eval_steps_to_success={det.mean_steps_to_success:.2f}"
            )

        cumulative_wall_time += time.time() - iter_start

        # logging must never kill a multi-hour run (see train_ppo_maniskill.py, 2026-08-31)
        if writer is not None:
            try:
                for key, value in metrics.items():
                    writer.add_scalar(key, value, global_step)
                writer.add_scalar("time/wall_clock_s", cumulative_wall_time, global_step)
                writer.add_scalar("train/iteration", iteration, global_step)
            except Exception as exc:
                print(f"[warn] TensorBoard write failed ({type(exc).__name__}: {exc}); disabling it")
                writer = None
        if args.track:
            try:
                wandb.log({**metrics, "env_step": global_step, "wall_time_s": cumulative_wall_time, "iteration": iteration})
            except Exception as exc:
                print(f"[warn] wandb.log failed ({type(exc).__name__}: {exc})")

        print(log_line, flush=True)

        if iteration % config["save_interval"] == 0 or iteration == total_iterations:
            try:
                ensure_dir(run_dir)
                agent.save(run_dir / f"iter_{iteration}.pt", iteration=iteration)
            except Exception as exc:
                print(f"[warn] checkpoint save failed ({type(exc).__name__}: {exc})")

    if writer is not None:
        writer.close()
    if args.track:
        wandb.finish()


if __name__ == "__main__":
    main()
