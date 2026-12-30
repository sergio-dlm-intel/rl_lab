"""Reference feasibility filter (#7). Run in .venv-mjw.

    .venv-mjw/bin/python scripts/check_feasibility.py [--task stack] [--out PATH]

Replays every Reference's Robot reference in MuJoCo Warp and flags those whose
Object reference cannot be reproduced (object pose or EE position exceed the
termination thresholds). Saves the ReferenceSet with the feasible mask and logs
infeasibility reasons.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from rl_lab.mimic import references, scene

DEFAULT_OUT_DIR = Path(scene.__file__).parent / "data"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="stack")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    demo_file = scene.CORE_D0_FILES[args.task]
    out = args.out or DEFAULT_OUT_DIR / f"refs_{args.task}_d0.h5"
    print(f"Building references for {args.task} from {demo_file} ...")
    ref_set = references.build_references(args.task, demo_file)

    infeasible_reasons: dict[str, list[str]] = {}

    def on_ref(i, n, demo, reasons):
        if reasons:
            infeasible_reasons[demo] = reasons
        status = "FEASIBLE" if not reasons else f"INFEASIBLE ({', '.join(reasons)})"
        print(f"  [{i + 1}/{n}] {demo}: {status}", flush=True)

    feasible = references.check_feasibility(ref_set, demo_file, on_ref=on_ref)

    n_feasible = int(feasible.sum())
    n_total = len(feasible)
    pct = 100.0 * n_feasible / n_total
    print(f"\nFeasible: {n_feasible}/{n_total} ({pct:.1f}%)")
    if infeasible_reasons:
        print("\nInfeasible references:")
        for demo, whys in sorted(infeasible_reasons.items()):
            print(f"  {demo}: {', '.join(whys)}")

    final = ref_set._replace(feasible=feasible)
    out.parent.mkdir(parents=True, exist_ok=True)
    references.save_references(final, out)
    print(f"\nSaved to {out}")

    summary_path = out.with_suffix(".json")
    summary = {
        "task": args.task,
        "total": n_total,
        "feasible": n_feasible,
        "pct": round(pct, 2),
        "thresholds": {
            "obj_pos_m": references.OBJ_POS_THRESHOLD_M,
            "obj_ori_rad": references.OBJ_ORI_THRESHOLD_RAD,
            "ee_pos_m": references.EE_POS_THRESHOLD_M,
        },
        "infeasible": infeasible_reasons,
    }
    summary_path.write_text(json.dumps(summary, indent=1) + "\n")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
