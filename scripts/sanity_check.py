"""
Physics sanity-check: random-action episodes with the MuJoCo viewer.

Verifies:
  - object rests on the floor (obj_z ~ 0.02) and moves when touched
  - goal marker is visible and correctly placed
  - lift bonus fires when obj_z > 0.08
  - success bonus fires when object is near goal while lifted

Usage:
    python scripts/sanity_check.py [--episodes N]
"""

import sys
import time
import argparse
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

from envs.so100_rl_env import SO100RLEnv

XML_PATH = ROOT_DIR / "assets" / "mujoco" / "so100_pos_ctrl.xml"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=5)
    args = parser.parse_args()

    env = SO100RLEnv(xml_path=XML_PATH, render_mode="human")

    for ep in range(args.episodes):
        obs, _ = env.reset()
        obj_z_init = env.data.body("object").xpos[2]
        goal_pos   = env.data.mocap_pos[env._goal_mocap_id].copy()
        print(f"\n── Episode {ep + 1} ──────────────────────────")
        print(f"  obj start z : {obj_z_init:.4f}  (expect ~0.02)")
        print(f"  goal pos    : {np.round(goal_pos, 3)}")

        done = False
        step = 0
        max_obj_z = obj_z_init
        lift_fired = False
        success_fired = False

        while not done:
            action = env.action_space.sample()
            _, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            step += 1

            obj_z = env.data.body("object").xpos[2]
            max_obj_z = max(max_obj_z, obj_z)

            if obj_z > 0.08 and not lift_fired:
                print(f"  [step {step:3d}] LIFT  — obj_z={obj_z:.3f}  reward={reward:.3f}")
                lift_fired = True

            if info["obj_to_goal_dist"] < 0.02 and obj_z > 0.08 and not success_fired:
                print(f"  [step {step:3d}] SUCCESS — obj_to_goal={info['obj_to_goal_dist']:.4f}")
                success_fired = True

            time.sleep(env.ctrl_timestep)  # real-time playback

        print(f"  steps={step}  max_obj_z={max_obj_z:.4f}  "
              f"ee_to_obj={info['ee_to_obj_dist']:.3f}  "
              f"obj_to_goal={info['obj_to_goal_dist']:.3f}")

    env.close()


if __name__ == "__main__":
    main()
