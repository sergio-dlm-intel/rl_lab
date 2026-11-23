"""
Fit the cube's shape and pose at episode reset and score the fits against ground truth.

Reads a log written by log_perception_rollouts.py, takes the reset frame (t = 0) of
every episode, builds the cube's point cloud from one of these sources:
  oracle        camera pixels under the simulator's cube mask
  honest        camera pixels above the table and off the robot
  mesh_visible  dense samples of the cube's collision mesh, camera-facing faces only (privileged)
  mesh_full     dense samples of the whole collision mesh surface (privileged)
and fits:
  obb          minimal-volume oriented bounding box (box baseline)
  sq           direct single-superquadric fit (superquadric baseline)
  superdec     pretrained SuperDec, normalised checkpoint, dominant primitive
  superdec_lm  SuperDec + its Levenberg-Marquardt refinement
Per-episode metrics (true cube half-size 12.5 mm):
  n_points  cube points in the reset frame
  pos_mm    |t_fit - p_gt|
  rot_deg   angle to the GT orientation, minimised over the 24 cube symmetries
  scale_mm  mean_i |a_i - 12.5 mm|


Example:
    python scripts/eval_reset_fit.py logs/perception_rollouts/iter_2500_seed90000_res128
"""

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

from mani_skill.utils.geometry.rotation_conversions import quaternion_to_matrix

from envs.object_perception import backproject, make_env, sample_object_surface
from envs.shape_fitting import SuperDecFitter, fit_obb, fit_superquadric, superquadric_log_f
from src.ex3_ppo_config import PPO_MANISKILL_PARAMETERS

CUBE_HALF = 0.0125
METHODS = ("obb", "sq", "superdec", "superdec_lm")
SOURCES = ("oracle", "honest", "mesh_visible", "mesh_full")


def cube_collision_mesh():
    env = make_env(PPO_MANISKILL_PARAMETERS, 1, "physx_cpu")
    env.reset(seed=0)
    mesh = env.unwrapped.cube.get_first_collision_mesh(to_world_frame=False)
    env.close()
    return mesh


def cube_symmetries():
    mats = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            M = np.zeros((3, 3))
            M[range(3), perm] = signs
            if np.linalg.det(M) > 0:
                mats.append(M)
    return torch.tensor(np.stack(mats), dtype=torch.float32)


def rotation_error_deg(R_fit, R_gt, symmetries):
    rel = R_gt.transpose(-1, -2) @ R_fit
    trace = torch.einsum("sij,bij->bs", symmetries.to(rel.device), rel)
    return torch.rad2deg(torch.acos(((trace.max(1).values - 1) / 2).clamp(-1, 1)))


def cube_iou(fit, gt_pose, n_samples, generator):
    """Monte Carlo IoU in a box around the GT cube large enough to hold both shapes."""
    p_gt, R_gt = gt_pose[:, :3], quaternion_to_matrix(gt_pose[:, 3:])
    reach = (fit["t"] - p_gt).norm(dim=-1) + fit["scale"].norm(dim=-1)
    extent = torch.clamp(reach, min=CUBE_HALF * 3**0.5, max=0.5)
    u = torch.rand(len(p_gt), n_samples, 3, generator=generator, device=p_gt.device) * 2 - 1
    u = u * extent[:, None, None] + p_gt[:, None]
    in_gt = torch.einsum("bji,bnj->bni", R_gt, u - p_gt[:, None]).abs().amax(-1) <= CUBE_HALF
    x = torch.einsum("bji,bnj->bni", fit["R"], u - fit["t"][:, None])
    if fit["shape"] is None:
        in_fit = (x.abs() / fit["scale"][:, None]).amax(-1) <= 1
    else:
        in_fit = superquadric_log_f(x, fit["scale"], fit["shape"]) <= 0
    return (in_gt & in_fit).sum(1) / (in_gt | in_fit).sum(1).clamp(min=1)


def run_method(name, clouds, device, superdec, batch):
    if name == "obb":
        return fit_obb(clouds, device)
    if name == "sq":
        return fit_superquadric(clouds, device)
    fitter = superdec[name]
    parts = [fitter.fit(clouds[i : i + batch]) for i in range(0, len(clouds), batch)]
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def summarize(values):
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return dict(median=float("nan"), mean=float("nan"), p90=float("nan"))
    return dict(median=float(np.median(v)), mean=float(v.mean()), p90=float(np.percentile(v, 90)))


def median_or_dash(summary, key):
    return f"{summary[key]['median']:>6.2f}" if key in summary else f"{'-':>6}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log_dir")
    parser.add_argument("--superdec_ckpt", default=str(ROOT_DIR.parent / "super_dec" / "checkpoints" / "normalized"))
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    parser.add_argument("--sources", nargs="+", default=list(SOURCES), choices=SOURCES)
    parser.add_argument("--mesh_points", type=int, default=4096, help="Samples on the mesh before back-face culling.")
    parser.add_argument("--min_points", type=int, default=5)
    parser.add_argument("--batch", type=int, default=8, help="SuperDec batch size (its LM step needs ~150 MB/cloud).")
    parser.add_argument("--iou_samples", type=int, default=50_000)
    parser.add_argument("--out", default=None, help="Default: <log_dir>/reset_fit.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log_dir = Path(args.log_dir)
    episodes = [np.load(f) for f in sorted(log_dir.glob("episode_*.npz"))]

    reset = {k: torch.as_tensor(np.stack([e[k][0] for e in episodes])).to(device)
             for k in ("depth", "mask_oracle", "mask_honest", "obj_pose")}
    K = torch.as_tensor(np.stack([e["intrinsic_cv"] for e in episodes])).to(device)
    E = torch.as_tensor(np.stack([e["extrinsic_cv"] for e in episodes])).to(device)
    points = backproject(reset["depth"], K, E)
    gt_pose = reset["obj_pose"]
    res = reset["depth"].shape[-1]

    print(f"{len(episodes)} episodes from {log_dir} ({res}x{res})\n")
    print("Cube points per frame (all logged steps / reset frame):")
    count_stats = {}
    for mask in ("oracle", "honest"):
        all_steps = np.concatenate([e[f"mask_{mask}"].sum((1, 2)) for e in episodes])
        at_reset = reset[f"mask_{mask}"].sum((1, 2)).cpu().numpy()
        count_stats[mask] = dict(
            all_steps=dict(zip(("min", "p10", "median", "p90", "max"), np.percentile(all_steps, [0, 10, 50, 90, 100]).tolist())),
            reset=dict(zip(("min", "p10", "median", "p90", "max"), np.percentile(at_reset, [0, 10, 50, 90, 100]).tolist())),
        )
        s, r = count_stats[mask]["all_steps"], count_stats[mask]["reset"]
        print(f"  {mask:<7} all steps: min {s['min']:.0f} | p10 {s['p10']:.0f} | median {s['median']:.0f} | "
              f"p90 {s['p90']:.0f} | max {s['max']:.0f}     reset: min {r['min']:.0f} | median {r['median']:.0f} | max {r['max']:.0f}")

    superdec = {}
    if "superdec" in args.methods:
        superdec["superdec"] = SuperDecFitter(args.superdec_ckpt, device)
    if "superdec_lm" in args.methods:
        superdec["superdec_lm"] = SuperDecFitter(args.superdec_ckpt, device, lm=True)

    symmetries = cube_symmetries()
    generator = torch.Generator(device=device).manual_seed(0)
    results = dict(log_dir=str(log_dir), resolution=res, point_counts=count_stats, fits={})

    clouds_by_source = {}
    mesh = cube_collision_mesh() if any(s.startswith("mesh") for s in args.sources) else None
    for source in args.sources:
        if source in ("oracle", "honest"):
            m = reset[f"mask_{source}"]
            ok = (m.sum((1, 2)) >= args.min_points).nonzero().flatten()
            clouds_by_source[source] = (ok, [points[i][m[i]] for i in ok.tolist()])
        else:
            camera_pos = None
            if source == "mesh_visible":
                camera_pos = -torch.einsum("bji,bj->bi", E[:, :, :3], E[:, :, 3])
            clouds = sample_object_surface(mesh, gt_pose, args.mesh_points, camera_pos)
            clouds_by_source[source] = (torch.arange(len(clouds), device=device), clouds)

    header = (f"{'source':<13}{'method':<13}{'n':>4}{'pts':>6}{'pos mm':>14}{'rot deg':>14}{'|a-h| mm':>10}"
              f"{'mean a mm':>10}{'eps1':>6}{'eps2':>6}{'prims':>6}{'IoU':>12}{'total s':>8}")
    print("\nReset-frame fits (median [p90]; IoU median [mean]):")
    print(header)
    for source, (ok, clouds) in clouds_by_source.items():
        for name in args.methods:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fit = run_method(name, clouds, device, superdec, args.batch)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            gt = gt_pose[ok]
            per_ep = dict(
                episode=ok.tolist(),
                n_points=[len(c) for c in clouds],
                pos_mm=((fit["t"] - gt[:, :3]).norm(dim=-1) * 1000).tolist(),
                rot_deg=rotation_error_deg(fit["R"], quaternion_to_matrix(gt[:, 3:]), symmetries).tolist(),
                scale_mm=((fit["scale"] - CUBE_HALF).abs().mean(-1) * 1000).tolist(),
                mean_a_mm=(fit["scale"].mean(-1) * 1000).tolist(),
                iou=cube_iou(fit, gt, args.iou_samples, generator).tolist(),
            )
            if fit["shape"] is not None:
                per_ep["eps1"], per_ep["eps2"] = fit["shape"][:, 0].tolist(), fit["shape"][:, 1].tolist()
            if "n_primitives" in fit:
                per_ep["n_primitives"] = fit["n_primitives"].tolist()
            summary = {k: summarize(v) for k, v in per_ep.items() if k not in ("episode",)}
            summary["seconds"] = elapsed
            results["fits"][f"{source}/{name}"] = dict(summary=summary, per_episode=per_ep)

            print(f"{source:<13}{name:<13}{len(ok):>4}{summary['n_points']['median']:>6.0f}"
                  f"{summary['pos_mm']['median']:>7.1f} [{summary['pos_mm']['p90']:>4.1f}]"
                  f"{summary['rot_deg']['median']:>7.1f} [{summary['rot_deg']['p90']:>4.1f}]"
                  f"{summary['scale_mm']['median']:>10.1f}{summary['mean_a_mm']['median']:>10.1f}"
                  f"{median_or_dash(summary, 'eps1')}{median_or_dash(summary, 'eps2')}"
                  f"{median_or_dash(summary, 'n_primitives')}"
                  f"{summary['iou']['median']:>6.2f} [{summary['iou']['mean']:.2f}]"
                  f"{elapsed:>8.2f}")

    out = Path(args.out) if args.out else log_dir / "reset_fit.json"
    out.write_text(json.dumps(results, indent=1))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
