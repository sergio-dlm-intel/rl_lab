"""
Prepare a HANDAL object as a Genesis asset (stage S0 of docs/2026-10-06_superquadric-grasping-plan.md):
watertight remesh, frame O from SuperDec, resting poses and a top-down grasp per pose.
Writes <out>/mesh.obj, <out>/asset.json and <out>/preview.png.

    python scripts/prepare_handal_asset.py --obj 24
"""

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402

from envs.handal_asset import PAD_HALF_V, PAD_HALF_W, prepare_asset  # noqa: E402


def draw_pose(ax, mesh, pose, title):
    T = np.array(pose["T"])
    pts = trimesh.sample.sample_surface(mesh, 4000, seed=0)[0] @ T[:3, :3].T + T[:3, 3]
    ax.scatter(*pts.T, s=0.5, c=np.asarray(mesh.visual.vertex_colors)[mesh.kdtree.query(
        (pts - T[:3, 3]) @ T[:3, :3])[1], :3] / 255.0, linewidths=0)
    g = pose["grasp"]
    if g is not None:
        c = T[:3, :3] @ np.array(g["center_O"]) + T[:3, 3]
        d = T[:3, :3] @ np.array(g["closing_dir_O"])
        e = np.cross([0.0, 0.0, 1.0], d)
        for side in (-1, 1):
            p = c + side * (g["width"] / 2 + 0.004) * d
            corners = [p + a * PAD_HALF_V * e + b * PAD_HALF_W * np.array([0, 0, 1.0]) for a, b in
                       ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]
            ax.plot(*np.array(corners).T, c="r", lw=2)
            ax.plot(*np.array([p + [0, 0, PAD_HALF_W], p + [0, 0, 0.12]]).T, c="r", lw=1)
    half = 0.6 * np.ptp(pts, 0).max()
    mid = (pts.max(0) + pts.min(0)) / 2
    for set_lim, m in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), mid):
        set_lim(m - half, m + half)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=30, azim=-60)
    ax.set_title(title, fontsize=9)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--obj", type=int, default=24)
    parser.add_argument("--models_dir", type=Path, default=Path.home() / "data/HANDAL/models")
    parser.add_argument("--out", type=Path, default=None, help="Default: assets/handal/obj_XXXXXX")
    parser.add_argument("--pitch", type=float, default=0.0015, help="Voxel remesh pitch (m).")
    args = parser.parse_args()
    name = f"obj_{args.obj:06d}"
    out = args.out or ROOT_DIR / "assets" / "handal" / name

    mesh, asset = prepare_asset(args.models_dir / f"{name}.ply", out, pitch=args.pitch)
    summary = {k: asset[k] for k in ("extents", "volume_m3", "com_O", "sq_union", "token_cache")}
    summary["stable_poses"] = [
        {"prob": round(p["prob"], 3), "height_mm": round(1e3 * p["height"]),
         "feasible_fraction": round(p["feasible_fraction"], 4),
         "grasp": None if p["grasp"] is None else {k: round(v, 4) for k, v in p["grasp"].items() if not isinstance(v, list)}}
        for p in asset["stable_poses"]
    ]
    print(json.dumps(summary, indent=1))

    n = len(asset["stable_poses"])
    fig = plt.figure(figsize=(4 * n, 4.2))
    for i, pose in enumerate(asset["stable_poses"]):
        g = pose["grasp"]
        title = f"pose {i}: p={pose['prob']:.2f}, h={1e3 * pose['height']:.0f} mm\n" + (
            f"grasp w={1e3 * g['width']:.0f} mm, COM off {1e3 * g['com_offset_along_pad']:.0f} mm" if g else "no top-down grasp")
        draw_pose(fig.add_subplot(1, n, i + 1, projection="3d"), mesh, pose, title)
    fig.suptitle(f"{name}: resting poses and top-down grasps (red: finger pads)")
    fig.tight_layout()
    fig.savefig(out / "preview.png", dpi=100)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
