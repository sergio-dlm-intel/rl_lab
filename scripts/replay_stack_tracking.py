"""Nominal joint-PD replay tracking error on the MimicGen Stack source demos (#3). Run in .venv-mjw.

    .venv-mjw/bin/python scripts/replay_stack_tracking.py [--demos demo_0 demo_1 ...]
"""

import argparse

import h5py
import numpy as np

from rl_lab.mimic import scene


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo-file", default=str(scene.DEMO_FILES["stack"]))
    parser.add_argument("--demos", nargs="*", help="default: all demos in the file")
    args = parser.parse_args()
    with h5py.File(args.demo_file, "r") as f:
        demos = args.demos or sorted(f["data"], key=lambda k: int(k.split("_")[1]))

    np.set_printoptions(precision=2, suppress=True)
    errors = []
    for demo in demos:
        model = scene.load_demo_model(args.demo_file, demo)
        ref = scene.robot_reference(model, args.demo_file, demo)
        qpos = scene.simulate(model, ref.qpos[0], ref.qvel[0], scene.replay_ctrl(ref))
        error = np.rad2deg(np.abs(qpos[:, scene.joint_qpos_ids(model, scene.ARM_JOINTS)] - ref.arm[1:]))
        fingers = qpos[:, scene.joint_qpos_ids(model, scene.FINGER_JOINTS)]
        gripper_mm = 1e3 * np.abs((fingers[:, 0] - fingers[:, 1]) / 2 - ref.gripper[1:])
        print(f"{demo} T={len(ref.arm)} arm max {error.max(0)} mean {error.mean(0)} deg | "
              f"gripper max {gripper_mm.max():.2f} mean {gripper_mm.mean():.2f} mm", flush=True)
        errors.append(error)

    errors = np.concatenate(errors)
    print(f"all ({len(demos)} demos, ARM_PD_HZ={scene.ARM_PD_HZ}): arm max {errors.max(0)} mean {errors.mean(0)} deg")


if __name__ == "__main__":
    main()
