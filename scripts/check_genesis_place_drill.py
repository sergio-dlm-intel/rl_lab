"""
Go/no-go checks for envs/genesis_place_drill.py (stage S1 of the drill plan in
docs/2026-10-06_superquadric-grasping-plan.md).

  scripted     an IK-scripted expert acting through the 8-D delta action space (S0's best top-down grasp per
               resting pose) solves the task, so reach, grasp detection, set-down, release and success agree
  determinism  rl.evaluation.evaluate twice on one token policy gives identical results (noise floor 0)
  throughput   env-steps/s of the training env under random actions, and peak GPU memory

    python scripts/check_genesis_place_drill.py --check all
"""

import argparse
import math
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

from envs.genesis_pick_cube import ARM_DELTA  # noqa: E402  (sets up genesis first)
from envs.genesis_place_drill import ACT_DIM, OBS_DIM, TOKEN_SPEC, FrankaPlaceDrillEnv  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from genesis.utils import geom as gu  # noqa: E402
from genesis.utils.video_encoder import VideoEncoder  # noqa: E402

from rl.evaluation import EVAL_SEED_BASE, evaluate  # noqa: E402
from src.ex3_ppo import PPOAgent  # noqa: E402

CHECKS = ("scripted", "determinism", "throughput")
DOWN_QUAT = (0.0, 1.0, 0.0, 0.0)
# (end step, target, gripper closed): pre-grasp, descend, close, lift, carry, lower, open, retreat
PHASES = ((20, "above_grasp", False), (32, "grasp", False), (38, "grasp", True), (55, "lift", True),
          (85, "above_goal", True), (105, "at_goal", True), (111, "at_goal", False), (10**9, "above_goal", False))


class Expert:
    def __init__(self, env):
        self.env = env
        dev = env.device
        self.down = torch.tensor(DOWN_QUAT, device=dev).expand(env.num_envs, 4)
        self.c = torch.zeros(env.num_envs, 3, device=dev)
        self.quat = self.down.clone()
        self.offset = torch.zeros(env.num_envs, 3, device=dev)

    def plan(self, idx):
        """Grasp centre and hand orientation for the envs in idx, from their current object pose."""
        env = self.env
        R = gu.quat_to_R(env.drill.get_quat()[idx])
        pose = env.pose_idx[idx]
        self.c[idx] = (R @ env.best_grasp["center_O"][pose][..., None])[..., 0] + env.drill.get_pos()[idx]
        d = (R @ env.best_grasp["closing_dir_O"][pose][..., None])[..., 0]
        # hand y (closing axis) is Rz(psi) (0, -1, 0) under the top-down quaternion
        psi = torch.atan2(d[:, 0], -d[:, 1])
        psi = torch.where(psi > math.pi / 2, psi - math.pi, torch.where(psi <= -math.pi / 2, psi + math.pi, psi))
        z = torch.zeros_like(psi)
        yaw_q = torch.stack([torch.cos(psi / 2), z, z, torch.sin(psi / 2)], 1)
        self.quat[idx] = gu.transform_quat_by_quat(self.down[idx], yaw_q)

    def act(self):
        env = self.env
        t = env.elapsed_steps
        fresh = t == 0
        if fresh.any():
            self.plan(fresh.nonzero()[:, 0])
        tcp, _ = env.tcp_pose()
        grab = t == PHASES[2][0] - 1
        self.offset[grab] = (tcp - env.drill.get_pos())[grab]
        phase = torch.bucketize(t.long(), torch.tensor([p[0] for p in PHASES], device=env.device), right=True)
        goal_tcp = env.goal_pos + self.offset
        targets = {
            "above_grasp": self.c + self.c.new_tensor([0, 0, 0.10]),
            "grasp": self.c,
            "lift": self.c + self.c.new_tensor([0, 0, 0.12]),
            "above_goal": goal_tcp + self.c.new_tensor([0, 0, 0.12]),
            "at_goal": goal_tcp + self.c.new_tensor([0, 0, 0.004]),
        }
        target = torch.zeros_like(self.c)
        closed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        for k, (_, name, close) in enumerate(PHASES):
            sel = phase == k
            target[sel] = targets[name][sel]
            closed[sel] = close
        q_goal = env.robot.inverse_kinematics(
            link=env._hand, pos=target, quat=self.quat, local_point=env._tcp_offset, max_solver_iters=50
        )
        q = env.robot.get_qpos()
        arm = ((q_goal[:, :7] - q[:, :7]) / ARM_DELTA).clamp(-1, 1)
        grip = torch.where(closed, -1.0, 1.0)[:, None]
        return torch.cat([arm, grip], 1)


def check_scripted(n_envs, seed, video_path=None):
    env = FrankaPlaceDrillEnv(n_envs, ignore_terminations=True, render_res=(320, 240) if video_path else None)
    expert = Expert(env)
    env.reset(seed=seed)
    stats = {k: torch.zeros(n_envs, dtype=torch.bool, device=env.device) for k in ("success", "lifted_once", "set_down")}
    video = VideoEncoder(str(video_path), 20) if video_path else None
    for _ in range(env.max_episode_steps):
        _, _, _, _, info = env.step(expert.act())
        info = info.get("final_info", info)
        for k in stats:
            stats[k] |= info[k]
        if video is not None:
            rgb = env.render()
            tiles = []
            for e in range(min(8, n_envs)):
                tile = np.ascontiguousarray(rgb[e])
                color = (80, 255, 80) if stats["success"][e] else (255, 255, 255)
                cv2.putText(tile, f"env {e} t={int(info['elapsed_steps'][e])}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
                tiles.append(tile)
            video.write(np.concatenate([np.concatenate(tiles[i : i + 4], 1) for i in range(0, len(tiles), 4)], 0))
    if video is not None:
        video.close()
    rates = {k: round(float(v.float().mean()), 3) for k, v in stats.items()}
    fail = (~stats["success"]).nonzero()[:, 0].tolist()
    rates["failed_envs_pose"] = {e: int(env.pose_idx[e]) for e in fail[:16]}
    return rates["success"] >= 0.9, rates


def make_agent(device, seed):
    torch.manual_seed(seed)
    return PPOAgent(OBS_DIM, ACT_DIM, [256, 256, 128], device=device, token_spec=TOKEN_SPEC)


def check_determinism(n_envs, seed):
    env = FrankaPlaceDrillEnv(n_envs)
    agent = make_agent(env.device, seed)
    a, b = evaluate(agent, env, n_episodes=n_envs), evaluate(agent, env, n_episodes=n_envs)
    same = all(
        np.array_equal(getattr(a, m).returns, getattr(b, m).returns) and np.array_equal(getattr(a, m).lengths, getattr(b, m).lengths)
        for m in ("deterministic", "stochastic")
    )
    return same, {"det_return": round(a.deterministic.mean_return, 4), "stoch_return": round(a.stochastic.mean_return, 4), "identical": same}


def check_throughput(n_envs, seed, n_steps=100):
    torch.cuda.reset_peak_memory_stats()
    env = FrankaPlaceDrillEnv(n_envs, ignore_terminations=True)
    agent = make_agent(env.device, seed)
    obs, _ = env.reset(seed=seed)
    for _ in range(5):
        obs, *_ = env.step(torch.rand(n_envs, ACT_DIM, device=env.device) * 2 - 1)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        for _ in range(n_steps):
            _, action, *_ = agent.select_action(obs)
            obs, *_ = env.step(action)
    torch.cuda.synchronize()
    sps = n_envs * n_steps / (time.perf_counter() - t0)
    return True, {"n_envs": n_envs, "env_steps_per_s": round(sps), "peak_torch_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", nargs="+", default=["all"], choices=("all",) + CHECKS)
    parser.add_argument("--n-envs", type=int, default=128)
    parser.add_argument("--throughput-envs", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=EVAL_SEED_BASE)
    parser.add_argument("--video", default=None, help="mosaic mp4 of the scripted expert (8 envs)")
    args = parser.parse_args()
    checks = CHECKS if "all" in args.check else tuple(c for c in CHECKS if c in args.check)

    results = {}
    if "scripted" in checks:
        results["scripted"] = check_scripted(args.n_envs, args.seed, args.video)
    if "determinism" in checks:
        results["determinism"] = check_determinism(args.n_envs, args.seed)
    if "throughput" in checks:
        results["throughput"] = check_throughput(args.throughput_envs, args.seed)
    print("\n=== FrankaPlaceDrill checks ===")
    for name, (ok, m) in results.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {m}")


if __name__ == "__main__":
    main()
