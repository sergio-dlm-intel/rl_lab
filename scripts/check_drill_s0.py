"""
Stage S0 of the drill pick-and-place (docs/2026-10-06_superquadric-grasping-plan.md): asset and gripper
go/no-go checks in Genesis, on the asset written by scripts/prepare_handal_asset.py.

  collision  CoACD convex decomposition vs the watertight mesh: hull count, volume, IoU, and the
             grasp width each resting pose's grasp would see on the hulls instead of the mesh
  settle     every resting pose stays put: change from placement over 1 s, drift over the next 1 s
  grasp      scripted top-down grasp, 15 cm lift, 20 cm carry, 1 s hold, under mass / friction /
             centre-of-mass randomization, once per finger force cap (step 2's 20 N, the real hand's 70 N)

Genesis uses the max of the two geoms' friction for a contact pair, and the Franka's finger geoms
have mu = 1, so fingers and table get a ~0 friction and the object's own mu sets every contact.

    python scripts/check_drill_s0.py --check all --video
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

# quadrants imports pip, after which setuptools' distutils shim breaks `import torch._dynamo`
os.environ.setdefault("QD_MANYLINUX2014_OK", "1")

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import trimesh  # noqa: E402
from scipy.spatial import Delaunay  # noqa: E402

import genesis as gs  # noqa: E402
from genesis.utils import geom as gu  # noqa: E402
from genesis.utils.video_encoder import VideoEncoder  # noqa: E402

from envs.handal_asset import PAD_HALF_V, PAD_HALF_W, load_asset  # noqa: E402

CHECKS = ("collision", "settle", "grasp")
HOME_Q = (0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.04, 0.04)
DOWN_QUAT = (0.0, 1.0, 0.0, 0.0)  # hand z down, fingers closing along world y
TCP_OFFSET = (0.0, 0.0, 0.1034)
PAD_CENTER, PAD_HALF_THICK = (0.0, 0.0055, 0.0445), 0.004  # fingertip_pad_collision_1, finger link frame
FINGER_OPEN, FINGER_CLOSED = 0.04, -0.01  # as the cube env: below the 0 limit, so the PD keeps squeezing
SPAWN_CENTER, SPAWN_HALF = (0.615, 0.0), 0.1
LOW_FRICTION = 0.01
NOMINAL_MASS, NOMINAL_MU = 1.2, 0.8
MASS_RANGE, MU_RANGE, COM_RANGE = (0.6, 2.0), (0.4, 1.2), 0.02
PHASES = (("settle", 100), ("pregrasp", 100), ("descend", 80), ("close", 50), ("lift", 100), ("carry", 150), ("hold", 100))
LIFT, CARRY, PREGRASP = 0.15, 0.20, 0.12


def verdict(ok):
    return "PASS" if ok else "FAIL"


def quat_angle_deg(a, b):
    return torch.rad2deg(2 * torch.acos((a * b).sum(-1).abs().clamp(max=1.0)))


def yaw_quat(yaw):
    z = torch.zeros_like(yaw)
    return torch.stack([torch.cos(yaw / 2), z, z, torch.sin(yaw / 2)], -1)


def pad_width(points, center, closing):
    """Outermost-point width a pair of pads at `center`, closing along `closing` (horizontal), would grip."""
    e = np.cross([0.0, 0.0, 1.0], closing)
    rel = points - center
    u, v, w = rel @ closing, rel @ e, rel[:, 2]
    pad = (np.abs(v) <= PAD_HALF_V) & (np.abs(w) <= PAD_HALF_W)
    return float(u[pad].max() - u[pad].min()) if pad.any() else float("nan")


def pct(x, qs=(0.5, 0.95)):
    x = x.float()
    return [round(float(x.quantile(q)), 2) for q in qs] + [round(float(x.max()), 2)] if len(x) else None


# ---------------------------------------------------------------- scene


class Ctx:
    pass


def build(args, mesh_path):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=0.01, substeps=1),
        rigid_options=gs.options.RigidOptions(
            batch_links_info=True,
            friction_cone=gs.friction_cone.elliptic,
            enable_torsional_friction=args.torsional,
        ),
        vis_options=gs.options.VisOptions(split_envs=True, shadow=False),
        show_viewer=False,
    )
    plane = scene.add_entity(gs.morphs.Plane())
    franka = scene.add_entity(
        gs.morphs.MJCF(file="xml/franka_emika_panda/panda.xml"), material=gs.materials.Rigid(gravity_compensation=1.0)
    )
    drill = scene.add_entity(
        gs.morphs.Mesh(
            file=str(mesh_path),
            pos=(*SPAWN_CENTER, 0.3),
            align=False,
            decompose_object_error_threshold=0.0,
            coacd_options=gs.options.CoacdOptions(threshold=args.coacd_threshold),
        ),
        material=gs.materials.Rigid(rho=1000.0, friction=1.0),
    )
    cam = scene.add_camera(res=(320, 240), pos=(1.25, -0.6, 0.5), lookat=(0.6, 0.0, 0.1), fov=40)
    scene.build(n_envs=args.n_envs)

    ctx = Ctx()
    ctx.scene, ctx.plane, ctx.franka, ctx.drill, ctx.cam = scene, plane, franka, drill, cam
    ctx.B, dev = args.n_envs, gs.device
    ctx.hand = franka.get_link("hand")
    ctx.fingers = (franka.get_link("left_finger"), franka.get_link("right_finger"))
    ctx.home = torch.tensor(HOME_Q, device=dev).expand(ctx.B, 9).contiguous()
    ctx.down = torch.tensor(DOWN_QUAT, device=dev).expand(ctx.B, 4).contiguous()
    ctx.tcp = torch.tensor(TCP_OFFSET, device=dev)
    ctx.pad = torch.tensor(PAD_CENTER, device=dev)
    franka.set_friction_ratio(torch.full((ctx.B, 2), LOW_FRICTION, device=dev), [f.idx_local for f in ctx.fingers])
    plane.set_friction_ratio(torch.full((ctx.B, 1), LOW_FRICTION, device=dev), [0])
    return ctx


def set_fingers(ctx, force):
    """PD saturating at `force` per finger 1 cm from target, closing at 0.2 m/s: step 2's gains scaled with the cap."""
    ctx.franka.set_dofs_kp(np.full(2, force / 0.01), [7, 8])
    ctx.franka.set_dofs_kv(np.full(2, force / 0.2), [7, 8])
    ctx.franka.set_dofs_force_range(np.full(2, -force), np.full(2, force), [7, 8])


def set_physics(ctx, mass, mu, com):
    ctx.drill.set_mass(mass)
    ctx.drill.set_friction_ratio(mu[:, None], [0])
    ctx.drill.set_links_COM(com[:, None], [0])


def place(ctx, rest_T, pose_idx, yaw, xy):
    """Frame O at (xy, rest height) in resting pose `pose_idx`, turned by `yaw` about the vertical."""
    T = rest_T[pose_idx]
    Rz = gu.quat_to_R(yaw_quat(yaw))
    quat = gu.R_to_quat(Rz @ T[:, :3, :3])
    pos = torch.cat([xy, T[:, 2:3, 3] + 0.001], 1)
    ctx.franka.set_qpos(ctx.home, zero_velocity=True)
    ctx.franka.control_dofs_position(ctx.home)
    ctx.drill.set_pos(pos, zero_velocity=True)
    ctx.drill.set_quat(quat, zero_velocity=True)
    return quat


def sample_reset(ctx, gen):
    u = torch.rand(ctx.B, 3, generator=gen).to(gs.device)
    xy = torch.tensor(SPAWN_CENTER, device=gs.device) + (2 * u[:, :2] - 1) * SPAWN_HALF
    return xy, 2 * math.pi * u[:, 2]


def render_tiles(ctx, envs, labels):
    rgb = np.asarray(torch.as_tensor(ctx.cam.render(rgb=True)[0]).cpu())
    tiles = []
    for e, text in zip(envs, labels):
        tile = np.ascontiguousarray(rgb[e])
        for i, line in enumerate(text.split("\n")):
            cv2.putText(tile, line, (5, 15 + 15 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    return tiles


def grid(tiles, cols):
    tiles = list(tiles) + [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
    return np.concatenate([np.concatenate(tiles[i : i + cols], 1) for i in range(0, len(tiles), cols)], 0)


# ---------------------------------------------------------------- checks


def check_collision(ctx, mesh, asset):
    hulls = []
    for g in ctx.drill.geoms:
        R = gu.quat_to_R(np.asarray(g.init_quat, dtype=np.float64))
        hulls.append(np.asarray(g.init_verts) @ R.T + np.asarray(g.init_pos))
    pitch = 0.002
    lo, hi = mesh.bounds
    pts = np.stack(np.meshgrid(*[np.arange(a, b, pitch) for a, b in zip(lo, hi)], indexing="ij"), -1).reshape(-1, 3)
    in_mesh = mesh.voxelized(0.0015).fill().is_filled(pts)
    in_hull = np.zeros(len(pts), dtype=bool)
    for v in hulls:
        in_hull |= Delaunay(v).find_simplex(pts) >= 0
    hull_meshes = [trimesh.convex.convex_hull(v) for v in hulls]
    hull_union = trimesh.util.concatenate(hull_meshes)
    aabb_err = float(np.abs(hull_union.bounds - mesh.bounds).max())

    # the grasp each resting pose would get: mesh width vs what the hulls offer at the same place
    surf_mesh = trimesh.sample.sample_surface(mesh, 50000, seed=0)[0]
    surf_hull = trimesh.sample.sample_surface(hull_union, 50000, seed=0)[0]
    width_diff = []
    for pose in asset["stable_poses"]:
        g = pose["grasp"]
        if g is None:
            width_diff.append(None)
            continue
        c, d = np.array(g["center_O"]), np.array(g["closing_dir_O"])
        R = np.array(pose["T"])[:3, :3]
        cr, dr = R @ c, R @ d
        wm = pad_width(surf_mesh @ R.T, cr, dr)
        wh = pad_width(surf_hull @ R.T, cr, dr)
        width_diff.append(round(1e3 * (wh - wm), 2))
    m = {
        "n_hulls": len(hulls),
        "hull_aabb_vs_mesh_max_err_mm": round(1e3 * aabb_err, 2),
        "hull_union_volume_over_mesh": round(float(in_hull.sum() / in_mesh.sum()), 3),
        "iou": round(float((in_hull & in_mesh).sum() / (in_hull | in_mesh).sum()), 3),
        "grasp_width_hull_minus_mesh_mm_per_pose": width_diff,
        "genesis_mass_rho1000_kg": round(float(ctx.drill.get_mass()[0]), 3),
        "mesh_mass_rho1000_kg": round(1000 * mesh.volume, 3),
    }
    side = [w for w in width_diff[:2] if w is not None]
    ok = aabb_err < 0.002 and len(side) == 2 and max(abs(w) for w in side) < 2.0
    return ok, m


def check_settle(ctx, asset, args):
    dev, B = gs.device, ctx.B
    rest_T = torch.tensor(np.array([p["T"] for p in asset["stable_poses"]]), dtype=torch.float32, device=dev)
    n_poses = len(rest_T)
    pose_idx = torch.arange(B, device=dev) % n_poses
    com = torch.tensor(asset["com_O"], device=dev).expand(B, 3)
    set_physics(ctx, torch.full((B,), NOMINAL_MASS, device=dev), torch.full((B,), NOMINAL_MU, device=dev), com)
    xy, yaw = sample_reset(ctx, torch.Generator().manual_seed(args.seed))
    q0 = place(ctx, rest_T, pose_idx, yaw, xy)
    for _ in range(100):
        ctx.scene.step()
    p1, q1 = ctx.drill.get_pos().clone(), ctx.drill.get_quat().clone()
    for _ in range(100):
        ctx.scene.step()
    p2, q2 = ctx.drill.get_pos(), ctx.drill.get_quat()
    change_deg = quat_angle_deg(q1, q0)
    drift_mm, drift_deg = 1e3 * (p2 - p1).norm(dim=-1), quat_angle_deg(q2, q1)

    per_pose = []
    for k in range(n_poses):
        sel = pose_idx == k
        per_pose.append({
            "prob": round(asset["stable_poses"][k]["prob"], 3),
            "change_deg_max": round(float(change_deg[sel].max()), 2),
            "drift_mm_max": round(float(drift_mm[sel].max()), 3),
            "drift_deg_max": round(float(drift_deg[sel].max()), 3),
        })
    stable = [k for k, p in enumerate(per_pose) if p["change_deg_max"] < 5.0]
    first = [int((pose_idx == k).nonzero()[0, 0]) for k in range(n_poses)]
    labels = [f"pose {k} p={p['prob']:.2f}\nchange {p['change_deg_max']:.1f} deg" for k, p in enumerate(per_pose)]
    cv2.imwrite(os.path.join(args.out, "settle_mosaic.png"), grid(render_tiles(ctx, first, labels), 4)[..., ::-1])
    m = {"per_pose": per_pose, "stable_in_sim": stable}
    ok = bool(drift_mm[torch.isin(pose_idx, torch.tensor(stable, device=dev))].max() < 2.0) and {0, 1} <= set(stable)
    return ok, m


def grasp_conditions(ctx, asset, poses, gen):
    """Per env: resting pose, mass, mu, COM. Quarter 'corner' (2 kg, mu 0.4), quarter 'twist' (corner + COM 2 cm
    along the pads, the lever gravity turns into a spin about the closing axis), half random."""
    dev, B = gs.device, ctx.B
    pose_idx = torch.tensor(poses, device=dev)[torch.arange(B, device=dev) % len(poses)]
    u = torch.rand(B, 5, generator=gen).to(dev)
    lo, hi = MASS_RANGE
    mass = lo * (hi / lo) ** u[:, 0]
    mu = MU_RANGE[0] + (MU_RANGE[1] - MU_RANGE[0]) * u[:, 1]
    com_O = torch.tensor(asset["com_O"], device=dev)
    offset = (2 * u[:, 2:5] - 1) * COM_RANGE
    group = np.array(["random"] * B, dtype=object)
    n4 = B // 4
    corner, twist = slice(0, n4), slice(n4, 2 * n4)
    mass[: 2 * n4], mu[: 2 * n4] = MASS_RANGE[1], MU_RANGE[0]
    offset[corner] = 0.0
    pad_axis = []
    for p in asset["stable_poses"]:
        R = np.array(p["T"])[:3, :3]
        d_rest = R @ np.array(p["grasp"]["closing_dir_O"]) if p["grasp"] else np.array([1.0, 0, 0])
        pad_axis.append(R.T @ np.cross([0.0, 0.0, 1.0], d_rest))
    pad_axis = torch.tensor(np.array(pad_axis), dtype=torch.float32, device=dev)
    offset[twist] = COM_RANGE * pad_axis[pose_idx[twist]]
    group[corner], group[twist] = "corner", "twist"
    return pose_idx, mass, mu, com_O + offset, group


def run_grasp(ctx, asset, args, force, video=None):
    dev, B = gs.device, ctx.B
    set_fingers(ctx, force)
    gen = torch.Generator().manual_seed(args.seed)
    pose_idx, mass, mu, com, group = grasp_conditions(ctx, asset, args.grasp_poses, gen)
    set_physics(ctx, mass, mu, com)
    rest_T = torch.tensor(np.array([p["T"] for p in asset["stable_poses"]]), dtype=torch.float32, device=dev)
    c_O = torch.tensor([p["grasp"]["center_O"] for p in asset["stable_poses"]], device=dev)[pose_idx]
    d_O = torch.tensor([p["grasp"]["closing_dir_O"] for p in asset["stable_poses"]], device=dev)[pose_idx]
    width = torch.tensor([p["grasp"]["width"] for p in asset["stable_poses"]], device=dev)[pose_idx]
    xy, yaw = sample_reset(ctx, gen)
    q_placed = place(ctx, rest_T, pose_idx, yaw, xy)

    snap, goal, finger = {}, ctx.home[:, :7].clone(), torch.full((B, 2), FINGER_OPEN, device=dev)
    for name, n_steps in PHASES:
        start = ctx.franka.get_qpos()[:, :7].clone() if name != "settle" else goal.clone()
        if name == "pregrasp":
            R = gu.quat_to_R(ctx.drill.get_quat())
            c = ctx.drill.get_pos() + (R @ c_O[..., None])[..., 0]
            d = (R @ d_O[..., None])[..., 0]
            d[:, 2] = 0.0
            d = d / d.norm(dim=-1, keepdim=True)
            psi = torch.atan2(d[:, 0], -d[:, 1])
            psi = torch.where(psi > math.pi / 2, psi - math.pi, torch.where(psi <= -math.pi / 2, psi + math.pi, psi))
            hand_quat = gu.transform_quat_by_quat(ctx.down, yaw_quat(psi))
            carry_dy = torch.where(c[:, 1] >= 0, -CARRY, CARRY)
        if name in ("pregrasp", "descend", "lift", "carry"):
            off = {"pregrasp": (0, PREGRASP), "descend": (0, 0.0), "lift": (0, LIFT), "carry": (1, LIFT)}[name]
            target = c.clone()
            target[:, 1] += carry_dy * off[0]
            target[:, 2] += off[1]
            goal = ctx.franka.inverse_kinematics(
                link=ctx.hand, pos=target, quat=hand_quat, local_point=ctx.tcp, max_solver_iters=50
            )[:, :7]
        if name == "close":
            finger[:] = FINGER_CLOSED
        for t in range(n_steps):
            alpha = min(1.0, (t + 1) / (0.8 * n_steps))
            ctx.franka.control_dofs_position(start + (goal - start) * alpha, list(range(7)))
            ctx.franka.control_dofs_position(finger, [7, 8])
            ctx.scene.step()
            if video is not None and t % 4 == 0:
                video.write(grid(render_tiles(ctx, args.video_envs, [f"{group[e]} {float(mass[e]):.1f} kg mu {float(mu[e]):.2f}\n{name}" for e in args.video_envs]), 4))
        hp, hq = ctx.hand.get_pos(), ctx.hand.get_quat()
        pads = [f.get_pos() + gu.transform_by_quat(ctx.pad.expand(B, 3), f.get_quat()) for f in ctx.fingers]
        snap[name] = {
            "obj_pos": ctx.drill.get_pos().clone(), "obj_quat": ctx.drill.get_quat().clone(),
            "hand_pos": hp.clone(), "hand_quat": hq.clone(),
            "tcp": hp + gu.transform_by_quat(ctx.tcp.expand(B, 3), hq),
            "hand_y": gu.quat_to_R(hq)[..., :, 1],
            "pad_gap": ((pads[0] - pads[1]) * gu.quat_to_R(hq)[..., :, 1]).sum(-1).abs() - 2 * PAD_HALF_THICK,
        }

    def in_hand(s):
        inv = gu.inv_quat(s["hand_quat"])
        return gu.transform_by_quat(s["obj_pos"] - s["hand_pos"], inv), gu.transform_quat_by_quat(s["obj_quat"], inv)

    tipped = quat_angle_deg(snap["settle"]["obj_quat"], q_placed) > 5.0
    align = (snap["descend"]["hand_y"] * d).sum(-1).abs()
    tcp_err_mm = 1e3 * (snap["descend"]["tcp"] - c).norm(dim=-1)
    lifted = (snap["hold"]["obj_pos"][:, 2] - snap["settle"]["obj_pos"][:, 2]) > 0.10
    (r_close, o_close), (r_lift, o_lift), (r_end, o_end) = in_hand(snap["close"]), in_hand(snap["lift"]), in_hand(snap["hold"])
    slip_carry_mm, slip_carry_deg = 1e3 * (r_end - r_lift).norm(dim=-1), quat_angle_deg(o_end, o_lift)
    slip_total_mm, slip_total_deg = 1e3 * (r_end - r_close).norm(dim=-1), quat_angle_deg(o_end, o_close)
    penetration_mm = 1e3 * (width - snap["hold"]["pad_gap"])

    groups = {}
    for name in ("corner", "twist", "random"):
        sel = torch.tensor(group == name, device=dev) & ~tipped
        held = sel & lifted
        groups[name] = {
            "n": int(sel.sum()),
            "lift_rate": round(float(lifted[sel].float().mean()), 3) if sel.any() else None,
            "slip_carry_mm_p50_p95_max": pct(slip_carry_mm[held]),
            "slip_carry_deg_p50_p95_max": pct(slip_carry_deg[held]),
            "slip_total_mm_p50_p95_max": pct(slip_total_mm[held]),
            "penetration_mm_p50_p95_max": pct(penetration_mm[held]),
        }
    dropped = (~lifted & ~tipped).nonzero()[:, 0].tolist()
    worst = int(torch.where(lifted, slip_carry_deg, -1.0).argmax())
    com_off = com - torch.tensor(asset["com_O"], device=dev)
    m = {
        "finger_force_N": force,
        "tipped_at_reset": int(tipped.sum()),
        "hand_closing_axis_alignment_min": round(float(align.min()), 4),
        "tcp_err_at_grasp_mm_p50_max": [round(float(tcp_err_mm.median()), 1), round(float(tcp_err_mm.max()), 1)],
        "groups": groups,
        "worst_slip_env": {
            "env": worst, "group": group[worst], "pose": int(pose_idx[worst]), "mass": round(float(mass[worst]), 2),
            "mu": round(float(mu[worst]), 2), "com_offset_mm": [round(1e3 * float(x), 1) for x in com_off[worst]],
            "slip_carry_mm": round(float(slip_carry_mm[worst]), 2), "slip_carry_deg": round(float(slip_carry_deg[worst]), 2),
        },
        "dropped_envs": [{"env": e, "group": group[e], "pose": int(pose_idx[e]), "mass": round(float(mass[e]), 2),
                          "mu": round(float(mu[e]), 2)} for e in dropped[:12]],
        "solver_error_envs": int(ctx.scene.rigid_solver.get_error_envs_mask().sum()),
    }
    corner = groups["corner"]
    ok = (
        corner["lift_rate"] == 1.0
        and corner["slip_carry_mm_p50_p95_max"] is not None
        and corner["slip_carry_mm_p50_p95_max"][2] < 5.0
        and groups["random"]["lift_rate"] >= 0.95
        and m["solver_error_envs"] == 0
    )
    return bool(ok), m


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", nargs="+", default=["all"], choices=("all",) + CHECKS)
    parser.add_argument("--asset", type=Path, default=ROOT_DIR / "assets" / "handal" / "obj_000024")
    parser.add_argument("--n-envs", type=int, default=64)
    parser.add_argument("--coacd-threshold", type=float, default=0.05)
    parser.add_argument("--torsional", action="store_true", help="torsional friction at contacts")
    parser.add_argument("--forces", type=float, nargs="+", default=[20.0, 70.0], help="finger force caps (N)")
    parser.add_argument("--grasp-poses", type=int, nargs="+", default=[0, 1], help="resting poses to grasp from")
    parser.add_argument("--video", action="store_true", help="mosaic video of the grasp at the largest force")
    parser.add_argument("--video-envs", type=int, nargs="+", default=[0, 1, 16, 17, 32, 33, 34, 35])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="logs/drill_s0")
    args = parser.parse_args()
    checks = CHECKS if "all" in args.check else tuple(c for c in CHECKS if c in args.check)
    os.makedirs(args.out, exist_ok=True)

    mesh_path, asset = load_asset(args.asset)
    mesh = trimesh.load(mesh_path, force="mesh")
    gs.init(backend=gs.gpu, precision="32", seed=args.seed, logging_level="warning")
    ctx = build(args, mesh_path)

    results = {}
    if "collision" in checks:
        results["collision"] = check_collision(ctx, mesh, asset)
    if "settle" in checks:
        results["settle"] = check_settle(ctx, asset, args)
    if "grasp" in checks:
        for force in args.forces:
            video = None
            if args.video and force == max(args.forces):
                video = VideoEncoder(os.path.join(args.out, f"grasp_{force:.0f}N.mp4"), 25)
            results[f"grasp_{force:.0f}N"] = run_grasp(ctx, asset, args, force, video)
            if video is not None:
                video.close()

    print("\n=== Drill S0 ===")
    for name, (ok, metrics) in results.items():
        print(f"[{verdict(ok)}] {name}: {json.dumps(metrics)}")
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump({"args": {k: str(v) for k, v in vars(args).items()}, **{k: {"pass": ok, **m} for k, (ok, m) in results.items()}}, f, indent=2)


if __name__ == "__main__":
    main()
