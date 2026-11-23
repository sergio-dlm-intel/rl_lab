"""
Log frozen-policy rollouts with perception data, for offline tracking studies.

Replays the deterministic pass of the frozen evaluation protocol with the same env
stack as rl/evaluation.py (ManiSkillVectorEnv, auto_reset=True): num_envs envs,
reset(seed=EVAL_SEED_BASE, reconfigure=True), and the first episode of every env,
the policy acting on GT state. The stack must match: on the GPU sim, partial
auto-resets perturb the other envs, so a no-reset rollout diverges from the
scored episodes. Writes <out>/episode_XXX.npz per env, indexed by t = 0..T
(t = 0 is the reset frame, T the terminal step):
  depth, segmentation        (T+1,H,W) int16   base camera, depth in mm
  mask_oracle, mask_honest   (T+1,H,W) bool
  obj_pose, tcp_pose         (T+1,7)   [p, wxyz], ground truth
  goal_pos (T+1,3), is_grasped (T+1,), qpos (T+1,6), link_poses (T+1,L,7)
  phase (T+1,) int8          0 free, 1 occluded, 2 grasped (see meta.json)
  action (T,6), reward (T,), success (T,)
  intrinsic_cv (3,3), extrinsic_cv (3,4)
and <out>/meta.json with the settings and an honest-vs-oracle segmentation summary.

Example:
    python scripts/log_perception_rollouts.py --model_path ../../checkpoints/rl_models/iter_2500.pt
"""

import argparse
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

import mani_skill.envs  # noqa: F401  (registers ManiSkill tasks with gym)
from mani_skill.utils.gym_utils import find_max_episode_steps_value
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv

from envs.object_perception import make_env
from rl.evaluation import EVAL_SEED_BASE
from rl.networks import GaussianActor
from src.ex3_ppo_config import PPO_MANISKILL_PARAMETERS

QPOS = slice(0, 6)
IS_GRASPED = 12
TCP_POSE = slice(13, 20)
GOAL_POS = slice(20, 23)
PHASES = ("free", "occluded", "grasped")


def snapshot(env, obs):
    P = env.perception
    frame = {k: P[k] for k in ("depth", "segmentation", "mask_oracle", "mask_honest", "link_poses")}
    frame.update(
        obj_pose=env.unwrapped.cube.pose.raw_pose,
        tcp_pose=obs[:, TCP_POSE],
        goal_pos=obs[:, GOAL_POS],
        is_grasped=obs[:, IS_GRASPED] > 0.5,
        qpos=obs[:, QPOS],
    )
    return {k: v.cpu() for k, v in frame.items()}


class FrameRecorder(gym.Wrapper):
    """Records every step before ManiSkillVectorEnv's auto-reset overwrites it; only the first reset is kept."""

    def __init__(self, env):
        super().__init__(env)
        self.frames, self.actions, self.rewards, self.successes, self.dones = [], [], [], [], []

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        if not self.frames:
            self.frames.append(snapshot(self.env, obs))
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(snapshot(self.env, obs))
        self.actions.append(action.cpu())
        self.rewards.append(reward.cpu())
        self.successes.append(info["success"].cpu())
        self.dones.append((terminated | truncated).cpu())
        return obs, reward, terminated, truncated, info


def label_phases(is_grasped, n_oracle, occluded_frac):
    """Grasped wins; otherwise occluded when fewer cube pixels than occluded_frac x the reset frame."""
    phase = np.zeros(len(n_oracle), dtype=np.int8)
    phase[n_oracle < occluded_frac * n_oracle[0]] = 1
    phase[is_grasped] = 2
    return phase


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--num_envs", type=int, default=PPO_MANISKILL_PARAMETERS["num_eval_envs"])
    parser.add_argument("--seed", type=int, default=EVAL_SEED_BASE)
    parser.add_argument("--camera_resolution", type=int, default=None, help="Base camera side; env default is 128.")
    parser.add_argument("--occluded_frac", type=float, default=0.5)
    parser.add_argument("--out", default=None, help="Default: logs/perception_rollouts/<ckpt>_seed<seed>_res<res>")
    args = parser.parse_args()

    config = PPO_MANISKILL_PARAMETERS
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sim_backend = "physx_cuda" if device.type == "cuda" else "physx_cpu"

    perception_env = make_env(config, args.num_envs, sim_backend, perception=True, camera_resolution=args.camera_resolution)
    max_steps = find_max_episode_steps_value(perception_env)
    recorder = FrameRecorder(perception_env)
    env = ManiSkillVectorEnv(recorder, auto_reset=True, ignore_terminations=False, record_metrics=True)
    obs_dim = env.single_observation_space.shape[0]
    act_dim = env.single_action_space.shape[0]

    model_path = Path(args.model_path).expanduser().resolve()
    actor = GaussianActor(obs_dim, act_dim, config["hidden_sizes"]).to(device).eval()
    actor.load_state_dict(torch.load(model_path, map_location=device)["actor"])

    obs, _ = env.reset(seed=args.seed, options={"reconfigure": True})
    res = perception_env.perception["depth"].shape[-1]
    out = Path(args.out) if args.out else ROOT_DIR / "logs" / "perception_rollouts" / f"{model_path.stem}_seed{args.seed}_res{res}"
    out.mkdir(parents=True, exist_ok=True)

    length = torch.full((args.num_envs,), max_steps, dtype=torch.long)
    finished = torch.zeros(args.num_envs, dtype=torch.bool)
    with torch.inference_mode():
        for t in range(1, max_steps + 1):
            obs, *_ = env.step(torch.clamp(actor.act_inference(obs), -1.0, 1.0))
            done = recorder.dones[-1]
            length[done & ~finished] = t
            finished |= done
            if bool(finished.all()):
                break

    frames = recorder.frames
    stacked = {k: torch.stack([f[k] for f in frames], 1).numpy() for k in frames[0]}
    actions = torch.stack(recorder.actions, 1).numpy()
    rewards = torch.stack(recorder.rewards, 1).numpy()
    successes = torch.stack(recorder.successes, 1).numpy()
    intrinsic = perception_env.perception["intrinsic_cv"].cpu().numpy()
    extrinsic = perception_env.perception["extrinsic_cv"].cpu().numpy()
    seg_names = {int(k): v.name for k, v in env.unwrapped.segmentation_id_map.items()}
    link_names = [link.name for link in env.unwrapped.agent.robot.links]
    env.close()

    stats = {p: dict(steps=0, oracle=0, honest=0, inter=0, empty_honest=0) for p in PHASES}
    fp_ids = np.zeros(2**15, dtype=np.int64)
    episode_success = []
    for i in range(args.num_envs):
        T = int(length[i])
        ep = {k: v[i, : T + 1] for k, v in stacked.items()}
        oracle, honest = ep["mask_oracle"], ep["mask_honest"]
        n_oracle = oracle.sum((1, 2))
        n_honest = honest.sum((1, 2))
        n_inter = (oracle & honest).sum((1, 2))
        ep["phase"] = label_phases(ep["is_grasped"], n_oracle, args.occluded_frac)
        for p, name in enumerate(PHASES):
            sel = ep["phase"] == p
            s = stats[name]
            s["steps"] += int(sel.sum())
            s["oracle"] += int(n_oracle[sel].sum())
            s["honest"] += int(n_honest[sel].sum())
            s["inter"] += int(n_inter[sel].sum())
            s["empty_honest"] += int(((n_honest == 0) & sel).sum())
        fp_ids += np.bincount(ep["segmentation"][honest & ~oracle].astype(np.int64), minlength=fp_ids.size)

        success = bool(successes[i, :T].any())
        episode_success.append(success)
        np.savez_compressed(
            out / f"episode_{i:03d}.npz",
            **ep,
            action=actions[i, :T],
            reward=rewards[i, :T],
            success=successes[i, :T],
            intrinsic_cv=intrinsic[i],
            extrinsic_cv=extrinsic[i],
        )

    summary = {}
    print(f"\n{'phase':<10}{'steps':>7}{'oracle px':>11}{'honest px':>11}{'precision':>11}{'recall':>8}{'IoU':>7}{'empty':>7}")
    for name, s in stats.items():
        n = max(s["steps"], 1)
        row = dict(
            steps=s["steps"],
            mean_oracle_px=s["oracle"] / n,
            mean_honest_px=s["honest"] / n,
            precision=s["inter"] / max(s["honest"], 1),
            recall=s["inter"] / max(s["oracle"], 1),
            iou=s["inter"] / max(s["oracle"] + s["honest"] - s["inter"], 1),
            empty_honest_frac=s["empty_honest"] / n,
        )
        summary[name] = row
        print(f"{name:<10}{row['steps']:>7}{row['mean_oracle_px']:>11.1f}{row['mean_honest_px']:>11.1f}"
              f"{row['precision']:>11.3f}{row['recall']:>8.3f}{row['iou']:>7.3f}{row['empty_honest_frac']:>7.3f}")
    fp_by_segment = {seg_names.get(k, str(k)): int(c) for k, c in enumerate(fp_ids) if c}
    success_rate = float(np.mean(episode_success))
    print(f"Honest false-positive pixels by true segment: {fp_by_segment}")
    print(f"Success rate (deterministic, {args.num_envs} episodes): {success_rate:.3f}")

    meta = dict(
        model_path=str(model_path),
        env_id=config["env_id"],
        seed=args.seed,
        num_episodes=args.num_envs,
        camera_resolution=res,
        sim_backend=sim_backend,
        perception=dict(
            table_z=perception_env.table_z, table_margin=perception_env.table_margin,
            robot_margin=perception_env.robot_margin, voxel_pitch=perception_env.voxel_pitch,
        ),
        phases=dict(
            names=list(PHASES),
            rule=f"grasped if is_grasped; else occluded if oracle px < {args.occluded_frac} x oracle px at t=0; else free",
        ),
        link_names=link_names,
        segmentation_ids=seg_names,
        success_rate=success_rate,
        episode_success=episode_success,
        episode_length=length.tolist(),
        segmentation_summary=summary,
        honest_fp_by_segment=fp_by_segment,
    )
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Wrote {args.num_envs} episodes to {out}")


if __name__ == "__main__":
    main()
