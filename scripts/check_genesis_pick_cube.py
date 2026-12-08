"""
Go/no-go checks for rl_lab/envs/genesis_pick_cube.py (step 2 of docs/2026-10-06_superquadric-grasping-plan.md).

  scripted  an IK-scripted expert acting through the 8-D delta action space solves the task, so the
            action bounds, gripper, grasp detection, reward and success are consistent
  determinism  rl_lab.rl.evaluation.evaluate twice on one policy gives identical results (noise floor 0)
  throughput   env-steps/s of the training env under random actions

    python scripts/check_genesis_pick_cube.py --check all
"""

import argparse
import math
import time

import numpy as np
import torch

from rl_lab.envs.genesis_franka import ARM_DELTA
from rl_lab.envs.genesis_pick_cube import FrankaPickCubeEnv
from rl_lab.geometry import quat_mul, yaw_quat
from rl_lab.rl.evaluation import evaluate
from rl_lab.rl.ppo import PPOAgent
from rl_lab.rl.ppo_config import CUBE

CHECKS = ("scripted", "determinism", "throughput")


def scripted_action(env, t, grasp_yaw):
    """Pre-grasp above the cube, descend, close, carry to the goal and hold; IK target -> joint delta action."""
    obj = env.object.get_pos()
    if t < 12:
        target, close = obj + obj.new_tensor([0.0, 0.0, 0.08]), False
    elif t < 20:
        target, close = obj, False
    elif t < 25:
        target, close = obj, True
    else:
        target, close = env.goal_pos, True
    down = obj.new_tensor([0.0, 1.0, 0.0, 0.0]).expand(len(grasp_yaw), 4)
    quat = quat_mul(yaw_quat(grasp_yaw), down)
    q_goal = env.robot.inverse_kinematics(
        link=env._hand, pos=target, quat=quat, local_point=env._tcp_offset, max_solver_iters=50
    )
    q = env.robot.get_qpos()
    arm = ((q_goal[:, :7] - q[:, :7]) / ARM_DELTA).clamp(-1, 1)
    grip = torch.full_like(arm[:, :1], -1.0 if close else 1.0)
    return torch.cat([arm, grip], 1)


def check_scripted(n_envs, seed):
    env = FrankaPickCubeEnv(n_envs)
    env.reset(seed=seed)
    # cube yaw folded to the face closest to the hand's rest yaw (fingers close along world y at yaw 0)
    q = env.object.get_quat()
    yaw = 2 * torch.atan2(q[:, 3], q[:, 0])
    grasp_yaw = torch.remainder(yaw + math.pi / 4, math.pi / 2) - math.pi / 4
    success = torch.zeros(n_envs, dtype=torch.bool, device=env.device)
    grasped = torch.zeros_like(success)
    done_once = torch.zeros_like(success)
    returns = torch.zeros(n_envs, device=env.device)
    obs_max = torch.zeros(env.single_observation_space.shape[0], device=env.device)
    for t in range(env.max_episode_steps):
        obs, reward, terminated, truncated, info = env.step(scripted_action(env, t, grasp_yaw))
        live = ~done_once
        returns += reward * live
        final = info.get("final_info", info)
        obs_max = torch.maximum(obs_max, info.get("final_observation", obs).abs().amax(0))
        grasped |= final["is_grasped"] & live
        done = terminated | truncated
        if done.any():
            success |= final["episode"]["success_once"] & done & live
            done_once |= done
    m = {
        "success_rate": round(float(success.float().mean()), 3),
        "grasped_rate": round(float(grasped.float().mean()), 3),
        "mean_return": round(float(returns.mean()), 2),
        "obs_abs_max": round(float(obs_max.max()), 2),
        "tau_ext_obs_abs_max": [round(float(x), 3) for x in obs_max[15:22]],
    }
    return m["success_rate"] >= 0.9, m


def make_agent(obs_dim, act_dim, device, seed):
    torch.manual_seed(seed)
    return PPOAgent(CUBE, obs_dim, act_dim, device)


def check_determinism(n_envs, seed, checkpoint):
    env = FrankaPickCubeEnv(n_envs)
    agent = make_agent(env.single_observation_space.shape[0], env.single_action_space.shape[0], env.device, seed)
    if checkpoint:
        agent.load(checkpoint)
    results = [evaluate(agent, env, n_episodes=n_envs) for _ in range(3)]
    det = [(r.deterministic.success_rate, r.deterministic.mean_return, r.deterministic.mean_length) for r in results]
    sto = [(r.stochastic.success_rate, r.stochastic.mean_return, r.stochastic.mean_length) for r in results]
    returns_equal = all(
        np.array_equal(results[0].deterministic.returns, r.deterministic.returns)
        and np.array_equal(results[0].stochastic.returns, r.stochastic.returns)
        for r in results[1:]
    )
    m = {"deterministic": det, "stochastic": sto, "per_episode_returns_bit_identical": returns_equal}
    return returns_equal, m


def check_throughput(n_envs, seed, n_steps=100):
    env = FrankaPickCubeEnv(n_envs, ignore_terminations=True)
    env.reset(seed=seed)
    g = torch.Generator(device=env.device).manual_seed(seed)
    act = lambda: torch.rand(n_envs, 8, generator=g, device=env.device) * 2 - 1  # noqa: E731
    for _ in range(10):
        env.step(act())
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_steps):
        env.step(act())
    torch.cuda.synchronize()
    sps = n_envs * n_steps / (time.perf_counter() - t0)
    return True, {"n_envs": n_envs, "env_steps_per_s": round(sps)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", nargs="+", default=["all"], choices=("all",) + CHECKS)
    parser.add_argument("--n-envs", type=int, default=128)
    parser.add_argument("--n-envs-throughput", type=int, default=1024)
    parser.add_argument("--checkpoint", default=None, help="policy for the determinism check (default: random init)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    checks = CHECKS if "all" in args.check else tuple(c for c in CHECKS if c in args.check)

    results = {}
    if "scripted" in checks:
        results["scripted"] = check_scripted(args.n_envs, args.seed)
    if "determinism" in checks:
        results["determinism"] = check_determinism(args.n_envs, args.seed, args.checkpoint)
    if "throughput" in checks:
        results["throughput"] = check_throughput(args.n_envs_throughput, args.seed)
    print("\n=== Genesis PickCube checks ===")
    for name, (ok, m) in results.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {m}")


if __name__ == "__main__":
    main()
