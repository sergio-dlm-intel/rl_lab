"""Genesis spike: step 1 of docs/2026-10-06_superquadric-grasping-plan.md.

Go/no-go checks, each printing PASS/FAIL with its metrics:
  hetero  a different mesh per environment: geometry, mass and pixels are per env
  render  batched depth + segmentation throughput, one fixed and one wrist camera
  lift    scripted top-down grasp, lift and hold of free objects: rest drift and in-hand slip
  reset   a replay after a reset is identical, and partial resets leave the other envs untouched
  dr      per-environment friction, mass and centre of mass reach the physics

    python scripts/genesis_spike.py --check all
"""

import argparse
import json
import os
import time

# quadrants imports pip, after which setuptools' distutils shim breaks `import torch._dynamo`
os.environ.setdefault("QD_MANYLINUX2014_OK", "1")

import cv2
import numpy as np
import torch
import trimesh

import genesis as gs
from genesis.utils import geom as gu
from genesis.utils.video_encoder import VideoEncoder

CHECKS = ("hetero", "render", "lift", "reset", "dr")
HOME_Q = (0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.04, 0.04)
DOWN_QUAT = (0.0, 1.0, 0.0, 0.0)  # hand z down, fingers closing along world y
TCP_OFFSET = (0.0, 0.0, 0.1034)  # hand frame -> fingertip centre
GRASP_FORCE = 20.0  # N per finger, cap of the finger PD
WORKSPACE = ((0.45, 0.6), (-0.1, 0.1))
PHASES = (("settle", 400), ("rest", 100), ("pregrasp", 100), ("descend", 80), ("close", 50), ("lift", 150), ("hold", 200))


def qmul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        -1,
    )


def qconj(q):
    return q * q.new_tensor([1.0, -1.0, -1.0, -1.0])


def qrot(q, v):
    return qmul(qmul(q, torch.cat([torch.zeros_like(v[..., :1]), v], -1)), qconj(q))[..., 1:]


def qangle_deg(a, b):
    return torch.rad2deg(2 * torch.acos((a * b).sum(-1).abs().clamp(max=1.0)))


def verdict(ok):
    return "PASS" if ok else "FAIL"


# ---------------------------------------------------------------- objects


def superquadric(scale, eps, n=32):
    e1, e2 = eps
    eta, omega = np.meshgrid(np.linspace(-np.pi / 2, np.pi / 2, n), np.linspace(-np.pi, np.pi, 2 * n))
    spow = lambda x, e: np.sign(x) * np.abs(x) ** e  # noqa: E731
    pts = np.stack(
        [
            scale[0] * spow(np.cos(eta), e1) * spow(np.cos(omega), e2),
            scale[1] * spow(np.cos(eta), e1) * spow(np.sin(omega), e2),
            scale[2] * spow(np.sin(eta), e1),
        ],
        -1,
    ).reshape(-1, 3)
    return trimesh.convex.convex_hull(pts)  # exact for eps <= 1, where superquadrics are convex


def make_objects(out_dir, n, seed):
    """Half single superquadrics, half unions of 2-3, origin at the volume centroid, graspable top-down along y."""
    rng = np.random.default_rng(seed)
    meshes = []
    while len(meshes) < n:
        n_parts = 1 if len(meshes) < n // 2 else int(rng.integers(2, 4))
        parts = []
        for k in range(n_parts):
            part = superquadric(rng.uniform(0.012, 0.03, 3), rng.uniform(0.2, 1.0, 2))
            if k:
                part.apply_transform(trimesh.transformations.random_rotation_matrix(rng.random(3)))
                part.apply_translation(rng.uniform(-0.025, 0.025, 3))
            parts.append(part)
        if not all(p.is_volume for p in parts):
            continue
        mesh = parts[0] if n_parts == 1 else trimesh.boolean.union(parts)
        if not mesh.is_watertight or mesh.body_count != 1:
            continue
        mesh.apply_translation(-mesh.center_mass)
        mesh.metadata["n_parts"] = n_parts
        # 80 mm Franka Hand stroke; tall enough that the fingertips clear the table
        if mesh.extents[1] > 0.07 or mesh.extents[2] < 0.025:
            continue
        meshes.append(mesh)
    os.makedirs(out_dir, exist_ok=True)
    paths = [os.path.join(out_dir, f"obj_{i:02d}.obj") for i in range(n)]
    for path, mesh in zip(paths, meshes):
        mesh.export(path)
    return paths, meshes


# ---------------------------------------------------------------- main scene


class Ctx:
    pass


def build_main_scene(args, paths, meshes):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=args.dt, substeps=args.substeps),
        rigid_options=gs.options.RigidOptions(
            batch_links_info=True,
            enable_torsional_friction=args.torsional,
            noslip_iterations=args.noslip,
            friction_cone=getattr(gs.friction_cone, args.friction_cone),
        ),
        vis_options=gs.options.VisOptions(split_envs=True, segmentation_level="entity", shadow=False),
        show_viewer=False,
    )
    scene.add_entity(gs.morphs.Plane())
    franka = scene.add_entity(gs.morphs.MJCF(file="xml/franka_emika_panda/panda.xml"))
    rest_z = [float(-m.bounds[0, 2]) + 0.001 for m in meshes]
    obj = scene.add_entity(
        [gs.morphs.Mesh(file=p, pos=(0.5, 0.0, z), align=False) for p, z in zip(paths, rest_z)],
        material=gs.materials.Rigid(rho=args.rho),
        surface=gs.surfaces.Default(color=(0.8, 0.3, 0.2)),
    )
    res = (args.res, args.res)
    base_cam = scene.add_camera(res=res, pos=(1.1, 0.0, 0.6), lookat=(0.5, 0.0, 0.05), fov=40)
    wrist_cam = scene.add_camera(res=res, pos=(0.0, 0.0, 1.0), lookat=(0.0, 0.0, 0.0), fov=70)
    # close-up of the object at its build pose (0.5, 0, rest_z), for the object mosaic
    obj_cam = scene.add_camera(res=(256, 256), pos=(0.68, -0.18, 0.14), lookat=(0.5, 0.0, 0.025), fov=30)
    # hand frame: z towards the fingers; camera on the hand's side, looking past the fingertips
    wrist_cam.attach(
        franka.get_link("hand"),
        gu.pos_lookat_up_to_T(np.array([0.06, 0.0, 0.0]), np.array([0.0, 0.0, 0.15]), np.array([1.0, 0.0, 0.0])),
    )
    # one batched camera: binding a camera to an env_idx crashes with split_envs in Genesis 1.4.3
    video_cam = (
        scene.add_camera(res=(480, 360), pos=(1.05, -0.55, 0.45), lookat=(0.52, 0.0, 0.17), fov=35, debug=True)
        if args.video_envs or args.video_mosaic
        else None
    )
    t0 = time.perf_counter()
    scene.build(n_envs=args.n_envs)
    print(f"[build] main scene, {args.n_envs} envs, {len(paths)} variants: {time.perf_counter() - t0:.1f}s")

    ctx = Ctx()
    ctx.scene, ctx.franka, ctx.obj, ctx.cams = scene, franka, obj, {"base": base_cam, "wrist": wrist_cam}
    ctx.video_cam, ctx.video_envs, ctx.out = video_cam, args.video_envs, args.out
    ctx.obj_cam = obj_cam
    ctx.B, ctx.meshes = args.n_envs, meshes
    ctx.hand = franka.get_link("hand")
    ctx.motors, ctx.fingers = np.arange(7), np.arange(7, 9)
    ctx.home = torch.tensor(HOME_Q, device=gs.device).expand(ctx.B, 9).contiguous()
    ctx.down = torch.tensor(DOWN_QUAT, device=gs.device).expand(ctx.B, 4).contiguous()
    ctx.tcp = torch.tensor(TCP_OFFSET, device=gs.device)
    # stiff PD capped at GRASP_FORCE: closing speed ~ force / kv, so thin objects are not tunnelled through
    franka.set_dofs_kp(np.array([2000.0, 2000.0]), ctx.fingers)
    franka.set_dofs_kv(np.array([100.0, 100.0]), ctx.fingers)
    franka.set_dofs_force_range(np.full(2, -GRASP_FORCE), np.full(2, GRASP_FORCE), ctx.fingers)

    # heterogeneous variants are dispatched to envs by Genesis; recover the assignment from the AABB at build pose
    ext = (lambda a: (a[:, 1] - a[:, 0]).cpu())(obj.get_AABB())
    var_ext = torch.tensor(np.array([m.extents for m in meshes]), dtype=ext.dtype)
    ctx.variant = (ext[:, None] - var_ext[None]).abs().sum(-1).argmin(1)
    ctx.aabb_err_mm = float((ext - var_ext[ctx.variant]).abs().max()) * 1e3
    ctx.rest_z = torch.tensor(rest_z, device=gs.device)[ctx.variant.to(gs.device)]
    ctx.obj_seg = next(k for k, v in scene.visualizer.segmentation_idx_dict.items() if v == obj.idx)
    # (variant, first env carrying it) for the lift mosaic video
    ctx.mosaic_envs = (
        [(v, int((ctx.variant == v).nonzero()[0, 0])) for v in torch.unique(ctx.variant).tolist()]
        if args.video_mosaic
        else []
    )
    return ctx


def reset(ctx, envs_idx, seed):
    """Home arm, object at a random xy on the table; draws are per env so they don't depend on who else resets."""
    envs_idx = torch.as_tensor(envs_idx, device=gs.device)
    u = torch.stack([torch.rand(2, generator=torch.Generator().manual_seed(seed * 1_000_003 + int(e))) for e in envs_idx])
    (x0, x1), (y0, y1) = WORKSPACE
    xy = torch.stack([x0 + (x1 - x0) * u[:, 0], y0 + (y1 - y0) * u[:, 1]], -1).to(gs.device)
    pos = torch.cat([xy, ctx.rest_z[envs_idx, None]], -1)
    quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=gs.device).expand(len(envs_idx), 4)
    home = ctx.home[envs_idx]
    ctx.franka.set_qpos(home, envs_idx=envs_idx, zero_velocity=True)
    ctx.franka.control_dofs_position(home[:, :7], ctx.motors, envs_idx=envs_idx)
    ctx.franka.control_dofs_position(home[:, 7:], ctx.fingers, envs_idx=envs_idx)
    ctx.obj.set_pos(pos, envs_idx=envs_idx, zero_velocity=True)
    ctx.obj.set_quat(quat, envs_idx=envs_idx, zero_velocity=True)


def apply(ctx, arm_target, close, held=None):
    """Arm joint targets; fingers driven shut when closing. Held envs stay at home with open fingers."""
    finger = ctx.home[:, 7:] * (0.0 if close else 1.0)
    if held is not None:
        arm_target = torch.where(held[:, None], ctx.home[:, :7], arm_target)
        finger = torch.where(held[:, None], ctx.home[:, 7:], finger)
    ctx.franka.control_dofs_position(arm_target, ctx.motors)
    ctx.franka.control_dofs_position(finger, ctx.fingers)


def record(ctx, rec):
    rec["obj_pos"].append(ctx.obj.get_pos())
    rec["obj_quat"].append(ctx.obj.get_quat())
    rec["hand_pos"].append(ctx.hand.get_pos())
    rec["hand_quat"].append(ctx.hand.get_quat())
    rec["qpos"].append(ctx.franka.get_qpos())


def stack(rec):
    return {k: torch.stack(v) if isinstance(v[0], torch.Tensor) else v for k, v in rec.items()}


def tile_grid(tiles, cols=4):
    tiles = list(tiles) + [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
    return np.concatenate([np.concatenate(tiles[i : i + cols], 1) for i in range(0, len(tiles), cols)], 0)


def lift_mosaic_frame(ctx, rgb, phase, t):
    """Half-size tile per object; the label turns green once the object is 15 cm above its rest height."""
    lifted = (ctx.obj.get_pos()[:, 2] - ctx.rest_z > 0.15).cpu()
    tiles = []
    for v, e in ctx.mosaic_envs:
        tile = cv2.resize(rgb[e], (rgb.shape[2] // 2, rgb.shape[1] // 2), interpolation=cv2.INTER_AREA)
        color = (80, 255, 80) if lifted[e] else (255, 255, 255)
        text = f"obj_{v:02d}  {phase}  {t:.1f}s"
        cv2.putText(tile, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
        tiles.append(tile)
    return tile_grid(tiles)


def scripted_episode(ctx, seed):
    """Closed-loop top-down grasp of the object centroid, 20 cm lift, hold. Records commands for open-loop replay."""
    reset(ctx, torch.arange(ctx.B), seed)
    videos = {e: VideoEncoder(os.path.join(ctx.out, f"lift_env{e:02d}.mp4"), 25) for e in ctx.video_envs}
    mosaic = VideoEncoder(os.path.join(ctx.out, "lift_mosaic.mp4"), 25) if ctx.mosaic_envs else None
    rec = {k: [] for k in ("arm_target", "close", "obj_pos", "obj_quat", "hand_pos", "hand_quat", "qpos")}
    goal = ctx.home[:, :7].clone()
    for name, n_steps in PHASES:
        start = goal.clone()
        if name == "pregrasp":
            grasp = ctx.obj.get_pos().clone()
            grasp[:, 2] = grasp[:, 2].clamp(min=0.02)
        if name in ("pregrasp", "descend", "lift"):
            lift = {"pregrasp": 0.12, "descend": 0.0, "lift": 0.20}[name]
            target = grasp + torch.tensor([0.0, 0.0, lift], device=gs.device)
            goal = ctx.franka.inverse_kinematics(link=ctx.hand, pos=target, quat=ctx.down, local_point=ctx.tcp)[:, :7]
        close = name in ("close", "lift", "hold")
        for t in range(n_steps):
            alpha = min(1.0, (t + 1) / (0.8 * n_steps))
            arm_target = start + (goal - start) * alpha
            apply(ctx, arm_target, close)
            ctx.scene.step()
            rec["arm_target"].append(arm_target)
            rec["close"].append(close)
            record(ctx, rec)
            # 4 steps of 10 ms per frame: real time at 25 fps
            if ctx.video_cam is not None and len(rec["close"]) % 4 == 0:
                rgb = torch.as_tensor(ctx.video_cam.render()[0]).cpu().numpy()
                for e, video in videos.items():
                    video.write(rgb[e])
                if mosaic is not None:
                    mosaic.write(lift_mosaic_frame(ctx, rgb, name, len(rec["close"]) * ctx.scene.dt))
    for video in [*videos.values(), mosaic]:
        if video is not None:
            video.close()
    return stack(rec)


def replay(ctx, rec_cmd, seed, partial=None):
    """Replay recorded commands open-loop; `partial=(t, envs_idx, seed)` resets those envs at step t and holds them."""
    reset(ctx, torch.arange(ctx.B), seed)
    rec = {k: [] for k in ("obj_pos", "obj_quat", "hand_pos", "hand_quat", "qpos")}
    held = torch.zeros(ctx.B, dtype=torch.bool, device=gs.device)
    for t, (arm_target, close) in enumerate(zip(rec_cmd["arm_target"], rec_cmd["close"])):
        if partial is not None and t == partial[0]:
            reset(ctx, partial[1], partial[2])
            held[partial[1]] = True
        apply(ctx, arm_target, close, held if partial is not None else None)
        ctx.scene.step()
        record(ctx, rec)
    return stack(rec)


def phase_end(name):
    t = 0
    for phase, n_steps in PHASES:
        t += n_steps
        if phase == name:
            return t - 1
    raise KeyError(name)


# ---------------------------------------------------------------- checks


def render_cams(ctx):
    return {name: cam.render(rgb=False, depth=True, segmentation=True)[1:3] for name, cam in ctx.cams.items()}


def save_mosaic(images, path, n=8):
    rows = []
    for name, (depth, seg) in images.items():
        d = np.clip(depth[:n] / 1.5, 0, 1)
        d = (255 * (1 - d)).astype(np.uint8)
        s = ((seg[:n] * 67) % 255).astype(np.uint8)
        rows.append(np.concatenate([np.concatenate(list(d), 1), np.concatenate(list(s), 1)], 0))
    cv2.imwrite(path, np.concatenate(rows, 0))


def save_object_mosaic(ctx, path, cols=4):
    """One close-up per variant, from the first env that carries it, labelled with parts and extents."""
    rgb = torch.as_tensor(ctx.obj_cam.render(rgb=True)[0]).cpu().numpy()
    tiles = []
    for v, mesh in enumerate(ctx.meshes):
        envs = (ctx.variant == v).nonzero()
        if not len(envs):
            continue
        tile = np.ascontiguousarray(rgb[int(envs[0, 0])][..., ::-1])
        n_parts = mesh.metadata["n_parts"]
        labels = (f"obj_{v:02d}  {n_parts} part{'s' * (n_parts > 1)}", "x".join(f"{1e3 * e:.0f}" for e in mesh.extents) + " mm")
        for i, text in enumerate(labels):
            cv2.putText(tile, text, (6, 18 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    cv2.imwrite(path, tile_grid(tiles, cols))


def check_hetero(ctx, args):
    save_object_mosaic(ctx, os.path.join(args.out, "objects_mosaic.png"))
    n_var = len(ctx.meshes)
    present = len(torch.unique(ctx.variant))
    # informational: Genesis derives inertia from the convex decomposition, which fills concavities of the unions
    volume = torch.tensor([m.volume for m in ctx.meshes], device=gs.device)[ctx.variant.to(gs.device)]
    mass_rel = ((ctx.obj.get_mass() - args.rho * volume) / (args.rho * volume)).cpu()
    mass_rel_per_var = [round(float(mass_rel[ctx.variant == v][0]), 3) for v in torch.unique(ctx.variant)]
    reset(ctx, torch.arange(ctx.B), args.seed)
    for _ in range(50):
        ctx.scene.step()
    images = render_cams(ctx)
    save_mosaic(images, os.path.join(args.out, "hetero_mosaic.png"))
    pix = torch.as_tensor(images["base"][1] == ctx.obj_seg).flatten(1).sum(1).float()
    per_var = torch.stack([pix[ctx.variant == v].mean() for v in torch.unique(ctx.variant)])
    m = {
        "variants_present": f"{present}/{n_var}",
        "aabb_vs_mesh_err_mm": round(ctx.aabb_err_mm, 2),
        "mass_vs_rho_volume_rel_err_per_variant": mass_rel_per_var,
        "base_cam_obj_pixels_min": int(pix.min()),
        "base_cam_obj_pixels_per_variant_cv": round(float(per_var.std() / per_var.mean()), 3),
    }
    ok = present == min(n_var, ctx.B) and ctx.aabb_err_mm < 2.0 and bool(pix.min() > 0)
    return ok, m


def check_render(ctx, args, n_iters=20):
    reset(ctx, torch.arange(ctx.B), args.seed)
    for _ in range(5):
        ctx.scene.step()
    render_cams(ctx)  # warm-up
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iters):
        ctx.scene.step()
    torch.cuda.synchronize()
    t_phys = (time.perf_counter() - t0) / n_iters
    t0 = time.perf_counter()
    for _ in range(n_iters):
        ctx.scene.step()
        render_cams(ctx)
    torch.cuda.synchronize()
    t_render = (time.perf_counter() - t0) / n_iters - t_phys
    fps = ctx.B * len(ctx.cams) / t_render
    m = {
        "res": args.res,
        "n_envs": ctx.B,
        "physics_env_steps_per_s": round(ctx.B / t_phys),
        "render_ms_per_step_all_cams": round(1e3 * t_render, 1),
        "depth_seg_cam_frames_per_s": round(fps),
        "renderer": "Rasterizer split_envs (gs-madrona BatchRenderer not installed)",
    }
    return fps >= args.min_render_fps, m


def check_lift(ctx, rec):
    t_settle, t_rest, t_hold0, t_end = phase_end("settle"), phase_end("rest"), phase_end("lift"), phase_end("hold")
    p, q = rec["obj_pos"], rec["obj_quat"]
    drift_mm = 1e3 * (p[t_rest] - p[t_settle]).norm(dim=-1)
    drift_deg = qangle_deg(q[t_rest], q[t_settle])
    lifted = (p[t_end, :, 2] - p[t_rest, :, 2]) > 0.15

    def in_hand(t):
        hq_inv = qconj(rec["hand_quat"][t])
        return qrot(hq_inv, p[t] - rec["hand_pos"][t]), qmul(hq_inv, q[t])

    (r0, o0), (r1, o1) = in_hand(t_hold0), in_hand(t_end)
    slip_mm = 1e3 * (r1 - r0).norm(dim=-1)[lifted]
    slip_deg = qangle_deg(o1, o0)[lifted]
    errors = int(ctx.scene.rigid_solver.get_error_envs_mask().sum())
    per_var = {
        int(v): round(float(lifted[(ctx.variant == v).to(gs.device)].float().mean()), 2)
        for v in torch.unique(ctx.variant)
    }
    m = {
        "rest_drift_mm_max": round(float(drift_mm.max()), 3),
        "rest_drift_deg_max": round(float(drift_deg.max()), 3),
        "rest_drift_mm_per_variant": {
            int(v): round(float(drift_mm[(ctx.variant == v).to(gs.device)].max()), 2) for v in torch.unique(ctx.variant)
        },
        "lift_rate": round(float(lifted.float().mean()), 3),
        "lift_rate_per_variant": per_var,
        "hold_slip_mm_median_p95": [round(float(x), 2) for x in slip_mm.quantile(torch.tensor([0.5, 0.95], device=gs.device))]
        if len(slip_mm)
        else None,
        "hold_slip_deg_median_p95": [round(float(x), 2) for x in slip_deg.quantile(torch.tensor([0.5, 0.95], device=gs.device))]
        if len(slip_deg)
        else None,
        "solver_error_envs": errors,
    }
    ok = (
        drift_mm.max() < 1.0
        and lifted.float().mean() >= 0.9
        and len(slip_mm) > 0
        and slip_mm.median() < 2.0
        and slip_mm.quantile(0.95) < 5.0
        and errors == 0
    )
    return bool(ok), m


def state(rec):
    return torch.cat([rec["obj_pos"], rec["obj_quat"], rec["qpos"]], -1)  # (T, B, 16)


def check_reset(ctx, rec_a, args):
    s_a = state(rec_a)
    s_a2 = state(replay(ctx, rec_a, args.seed))
    t_mid = phase_end("descend") + 1
    even = torch.arange(0, ctx.B, 2, device=gs.device)
    odd = torch.arange(1, ctx.B, 2, device=gs.device)
    s_b = state(replay(ctx, rec_a, args.seed, partial=(t_mid, even, args.seed + 1)))
    d_repeat = (s_a2 - s_a).abs().amax(dim=(1, 2))
    d_iso = (s_b[:, odd] - s_a[:, odd]).abs().amax(dim=(1, 2))
    first = lambda d: int((d > 1e-6).nonzero()[0, 0]) if (d > 1e-6).any() else None  # noqa: E731
    m = {
        "replay_max_abs_diff": float(d_repeat.max()),
        "replay_first_step_gt_1e-6": first(d_repeat),
        "partial_reset_untouched_envs_max_abs_diff": float(d_iso.max()),
        "partial_reset_first_step_gt_1e-6": first(d_iso),
        "partial_reset_at_step": t_mid,
    }
    return bool(d_repeat.max() <= 1e-5 and d_iso.max() <= 1e-5), m


def check_dr(args):
    """Box on a near-frictionless plane, so the box's own (randomized) friction sets the pair's coefficient."""
    out = os.path.join(args.out, "dr_box.obj")
    trimesh.creation.box((0.05, 0.05, 0.05)).export(out)
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=args.dt),
        rigid_options=gs.options.RigidOptions(
            batch_links_info=True, friction_cone=getattr(gs.friction_cone, args.friction_cone)
        ),
        show_viewer=False,
    )
    scene.add_entity(gs.morphs.Plane(), material=gs.materials.Rigid(friction=0.01))
    rest = torch.tensor([0.0, 0.0, 0.0251], device=gs.device)
    box = scene.add_entity(
        gs.morphs.Mesh(file=out, pos=tuple(rest.tolist()), align=False), material=gs.materials.Rigid(rho=500, friction=1.0)
    )
    B = args.n_envs
    scene.build(n_envs=B)
    g = torch.Generator().manual_seed(args.seed)
    mass = (0.05 + 0.45 * torch.rand(B, generator=g)).to(gs.device)
    mu = (0.1 + 0.5 * torch.rand(B, generator=g)).to(gs.device)  # below 1: a 5 cm cube tips instead of sliding at mu ~ 1
    box.set_mass(mass)
    box.set_friction_ratio(mu[:, None], links_idx_local=[0])
    box.set_links_COM(torch.zeros(B, 1, 3, device=gs.device))
    mass_readback = float((box.get_mass() - mass).abs().max())

    def place(vel=None):
        box.set_pos(rest.expand(B, 3), zero_velocity=True)
        box.set_quat(torch.tensor([1.0, 0, 0, 0], device=gs.device).expand(B, 4), zero_velocity=True)
        if vel is not None:
            box.set_dofs_velocity(vel)

    # mass: at rest the plane carries m g
    place()
    for _ in range(50):
        scene.step()
    fz = box.get_links_net_contact_force()[:, 0, 2]
    mass_err = float(((fz - mass * 9.81) / (mass * 9.81)).abs().max())

    # friction: sliding distance from 1 m/s against v^2 / (2 mu g)
    v0 = torch.zeros(B, 6, device=gs.device)
    v0[:, 0] = 1.0
    place(v0)
    for _ in range(int(1.5 / args.dt)):
        scene.step()
    dist = box.get_pos()[:, 0]
    pred = 1.0 / (2 * mu * 9.81)
    slide_rel_err = (dist - pred).abs() / pred
    corr = float(torch.corrcoef(torch.stack([dist, pred]))[0, 1])

    # centre of mass: shifted past the support edge the box tips, inside it it stays
    tip = torch.arange(B, device=gs.device) % 2 == 0
    com = torch.zeros(B, 1, 3, device=gs.device)
    com[:, 0, 0] = torch.where(tip, 0.035, 0.01)
    box.set_links_COM(com)
    com_readback = float((box.get_links_COM()[:, 0] - com[:, 0]).abs().max())
    place()
    for _ in range(100):
        scene.step()
    tilt = qangle_deg(box.get_quat(), torch.tensor([1.0, 0, 0, 0], device=gs.device).expand(B, 4))
    m = {
        "mass_readback_max_abs_err_kg": mass_readback,
        "mass_from_contact_force_max_rel_err": round(mass_err, 4),
        "slide_dist_vs_coulomb_corr": round(corr, 4),
        "slide_dist_rel_err_median_max": [round(float(slide_rel_err.median()), 3), round(float(slide_rel_err.max()), 3)],
        "com_readback_max_abs_err_m": com_readback,
        "tilt_deg_com_outside_min": round(float(tilt[tip].min()), 1),
        "tilt_deg_com_inside_max": round(float(tilt[~tip].max()), 2),
    }
    ok = (
        mass_readback < 1e-5
        and mass_err < 0.02
        and corr > 0.98
        and slide_rel_err.median() < 0.15
        and com_readback < 1e-6
        and tilt[tip].min() > 30
        and tilt[~tip].max() < 2
    )
    return bool(ok), m


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", nargs="+", default=["all"], choices=("all",) + CHECKS)
    parser.add_argument("--n-envs", type=int, default=64)
    parser.add_argument("--n-objects", type=int, default=16)
    parser.add_argument("--res", type=int, default=128)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--substeps", type=int, default=1)
    parser.add_argument("--torsional", action="store_true", help="torsional friction (point contacts can't resist spin)")
    parser.add_argument("--noslip", type=int, default=0, help="noslip solver iterations (pyramidal cone only)")
    # with the default pyramidal cone 78%% of the scripted grasps slip out; elliptic holds all of them
    parser.add_argument("--friction-cone", choices=("elliptic", "pyramidal"), default="elliptic")
    parser.add_argument("--rho", type=float, default=500.0)
    parser.add_argument("--min-render-fps", type=float, default=1000.0, help="provisional bar, depth+seg frames/s")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--video-envs", type=int, nargs="*", default=[], help="envs to film during the lift episode")
    parser.add_argument("--video-mosaic", action="store_true", help="4x4 video of the lift, one env per object")
    parser.add_argument("--out", default="logs/genesis_spike")
    args = parser.parse_args()
    checks = CHECKS if "all" in args.check else tuple(c for c in CHECKS if c in args.check)
    os.makedirs(args.out, exist_ok=True)

    gs.init(backend=gs.gpu, precision="32", seed=args.seed, logging_level="warning")
    results = {}
    if set(checks) & {"hetero", "render", "lift", "reset"}:
        paths, meshes = make_objects(os.path.join(args.out, "objects"), args.n_objects, args.seed)
        ctx = build_main_scene(args, paths, meshes)
        if "hetero" in checks:
            results["hetero"] = check_hetero(ctx, args)
        if "render" in checks:
            results["render"] = check_render(ctx, args)
        if "lift" in checks or "reset" in checks:
            rec_a = scripted_episode(ctx, args.seed)
            if "lift" in checks:
                results["lift"] = check_lift(ctx, rec_a)
            if "reset" in checks:
                results["reset"] = check_reset(ctx, rec_a, args)
    if "dr" in checks:
        results["dr"] = check_dr(args)

    print("\n=== Genesis spike ===")
    for name, (ok, metrics) in results.items():
        print(f"[{verdict(ok)}] {name}: {json.dumps(metrics)}")
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump({"args": vars(args), **{k: {"pass": ok, **m} for k, (ok, m) in results.items()}}, f, indent=2)


if __name__ == "__main__":
    main()
