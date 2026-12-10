"""Nominal joint-PD replay tracking error on the MimicGen Stack source demos (#3). Run in .venv-mjw.

    .venv-mjw/bin/python scripts/replay_stack_tracking.py [--demos demo_0 demo_1 ...] [--out PATH]

Writes per-demo and aggregate errors to rl_lab/mimic/data/nominal_tracking_stack.json (README table source).
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from rl_lab.mimic import scene

DEFAULT_OUT = Path(scene.__file__).parent / "data/nominal_tracking_stack.json"


def summarize(error: scene.TrackingError) -> dict:
    def r(x):
        return np.round(x, 3).tolist()

    return {
        "frames": len(error.gripper_mm),
        "arm_deg": {"max": r(error.arm_deg.max(0)), "mean": r(error.arm_deg.mean(0))},
        "arm_vel_deg_s": {"max": r(error.arm_vel_deg_s.max(0)), "mean": r(error.arm_vel_deg_s.mean(0))},
        "gripper_mm": {"max": r(error.gripper_mm.max()), "mean": r(error.gripper_mm.mean())},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo-file", default=str(scene.DEMO_FILES["stack"]))
    parser.add_argument("--demos", nargs="*", help="default: all demos in the file")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    with h5py.File(args.demo_file, "r") as f:
        demos = args.demos or sorted(f["data"], key=lambda k: int(k.split("_")[1]))

    per_demo, errors = {}, []
    for demo in demos:
        model = scene.load_demo_model(args.demo_file, demo)
        states = scene.demo_states(model, args.demo_file, demo)
        ctrl = scene.replay_ctrl(scene.robot_reference(model, states))
        error = scene.tracking_error(model, states, scene.simulate(model, states.qpos[0], states.qvel[0], ctrl))
        per_demo[demo] = summarize(error)
        print(demo, json.dumps(per_demo[demo]), flush=True)
        errors.append(error)

    aggregate = summarize(scene.TrackingError(*(np.concatenate(e) for e in zip(*errors))))
    print("all", json.dumps(aggregate))
    result = {
        "demo_file": Path(args.demo_file).name,
        "arm_joints": list(scene.ARM_JOINTS),
        "arm_pd_hz": scene.ARM_PD_HZ,
        "control_dt": scene.CONTROL_DT,
        "aggregate": aggregate,
        "per_demo": per_demo,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
