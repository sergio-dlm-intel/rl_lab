"""
HANDAL object assets for Genesis (drill pick-and-place, stage S0 of docs/2026-10-06_superquadric-grasping-plan.md).

prepare_asset() turns a HANDAL BOP model (mm, textured scan, not watertight) into an asset directory:
  mesh.obj     watertight voxel remesh in metres, origin at frame O, texture colours on the vertices
  asset.json   frame O, centre of mass, SuperDec tokens, resting poses and one top-down grasp per pose
  grasps.npz   per resting pose, N_GRASP_CANDIDATES feasible top-down grasps (centre, closing axis) in frame O
  tokens.npz   per resting pose and yaw bin, the SuperDec tokens of the world-aligned cloud at reset

Frame O: origin at the volume centroid of the union of SuperDec superquadrics (world z-up, no LM),
axes = the HANDAL model axes. Superquadric convention (SuperDec): x = R^T (p - t), and
F(x) = ((|x|/a1)^(2/e2) + (|y|/a2)^(2/e2))^(e2/e1) + (|z|/a3)^(2/e1) < 1 inside, with (e1, e2) = shape.
"""

import json
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree

SUPERDEC_CKPT = Path(__file__).resolve().parents[2] / "super_dec" / "checkpoints" / "normalized"
# SuperDec was trained y-up (ShapeNet); rotate -90 deg about x to go from z-up.
Z_UP_TO_Y_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])

# Franka Hand, in the grasp frame: u along the closing direction, v across the pad, w up from the TCP
PAD_HALF_V, PAD_HALF_W = 0.0085, 0.0085  # fingertip_pad_collision_1 in panda.xml
FINGER_TOP_W = 0.045  # finger base (hand z 0.0584) above the TCP (hand z 0.1034)
FINGERTIP_W = -0.009
HAND_HALF_U, HAND_HALF_V = 0.10, 0.035
MAX_HALF_OPEN = 0.037  # 0.04 stroke per finger, 3 mm margin
TABLE_CLEARANCE = 0.003
MAX_NORMAL_ANGLE_DEG = 35.0  # pad contact normal vs closing axis
MAX_NORMAL_Z_SUM = 0.1  # upward-facing contacts wedge the object down and out of the pads when squeezed
N_GRASP_CANDIDATES = 512
TOKEN_DIM = 18  # scale 3, shape 2, rotation 9 (row-major), translation 3, existence 1
YAW_STEP_DEG = 5.0


# ---------------------------------------------------------------- mesh


def repair_mesh(mesh, pitch):
    """Watertight solid from a scan soup: voxelize, fill, marching cubes, Taubin smoothing (keeps it closed)."""
    vox = mesh.voxelized(pitch).fill()
    solid = vox.marching_cubes
    solid.apply_transform(vox.transform)
    solid = trimesh.smoothing.filter_taubin(solid, iterations=10)
    if not solid.is_watertight:
        raise RuntimeError("voxel remesh is not watertight")
    # quadric decimation breaks watertightness on these remeshes, so the full resolution is kept
    colors = mesh.visual.to_color().vertex_colors if mesh.visual.kind in ("texture", "vertex") else None
    if colors is not None:
        _, idx = cKDTree(mesh.vertices).query(solid.vertices)
        solid.visual = trimesh.visual.ColorVisuals(solid, vertex_colors=colors[idx])
    return solid


# ---------------------------------------------------------------- SuperDec


def load_superdec(device, checkpoint=SUPERDEC_CKPT):
    from omegaconf import OmegaConf
    from superdec.superdec import SuperDec

    cfg = OmegaConf.load(Path(checkpoint) / "config.yaml")
    model = SuperDec(cfg.superdec).to(device).eval()
    state = torch.load(Path(checkpoint) / "ckpt.pt", map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    return model


@torch.no_grad()
def superdec_decompose(model, clouds, device):
    """World z-up clouds (B, N, 3) -> tokens in the same frame: scale (B,P,3), shape (B,P,2), rotate, trans, exist."""
    pts = clouds @ Z_UP_TO_Y_UP.T
    center = pts.mean(1, keepdims=True)
    norm = 2 * np.abs(pts - center).max(axis=(1, 2), keepdims=True)
    out = model(torch.as_tensor((pts - center) / norm, dtype=torch.float32, device=device))
    out = {k: v.cpu().numpy().astype(np.float64) for k, v in out.items() if isinstance(v, torch.Tensor)}
    return {
        "scale": out["scale"] * norm,
        "shape": out["shape"],
        "rotate": Z_UP_TO_Y_UP.T @ out["rotate"],
        "trans": (out["trans"] * norm + center) @ Z_UP_TO_Y_UP,
        "exist": out["exist"][..., 0],
    }


def superquadric_inside(points, scale, shape, rotate, trans):
    """(N, 3) points -> (N,) inside the union of the given superquadrics (P, ...)."""
    inside = np.zeros(len(points), dtype=bool)
    for a, (e1, e2), R, t in zip(scale, shape, rotate, trans):
        x = np.abs((points - t) @ R) / a
        with np.errstate(over="ignore"):
            f = (x[:, 0] ** (2 / e2) + x[:, 1] ** (2 / e2)) ** (e2 / e1) + x[:, 2] ** (2 / e1)
        inside |= f < 1
    return inside


# ---------------------------------------------------------------- grasps


@torch.no_grad()
def topdown_grasp(points, normals, com, device, yaw_step_deg=5.0, step=0.004):
    """
    Best top-down Franka Hand grasp on an object resting on z = 0, from its surface samples (N, 3) and normals.

    A candidate (yaw, centre) is feasible if the open fingers clear the object (all points within the
    finger slab are inside the stroke), the hand clears it from above, the outermost points on both
    sides touch the pads, the fingertips stay above the table, and the pad contacts are antipodal and
    not wedging (mean contact normals near the closing axis, not facing up). Score: the centre of mass
    offset along the pad (v), which gravity turns into a twist about the closing axis, then grasp
    asymmetry and contact normal quality.
    """
    P = torch.as_tensor(points, dtype=torch.float32, device=device)
    N = torch.as_tensor(normals, dtype=torch.float32, device=device)
    com = torch.as_tensor(com, dtype=torch.float32, device=device)
    cos_max = float(np.cos(np.deg2rad(MAX_NORMAL_ANGLE_DEG)))
    best, n_feasible, n_total = None, 0, 0
    feas_c, feas_d = [], []
    z_vals = torch.arange(-FINGERTIP_W + TABLE_CLEARANCE, float(P[:, 2].max()), step, device=device)
    for yaw in np.deg2rad(np.arange(0.0, 180.0, yaw_step_deg)):
        d = torch.tensor([np.cos(yaw), np.sin(yaw), 0.0], dtype=torch.float32, device=device)
        e = torch.tensor([-np.sin(yaw), np.cos(yaw), 0.0], dtype=torch.float32, device=device)
        U, V, W = P @ d, P @ e, P[:, 2]
        Nd = N @ d
        cu = torch.arange(float(U.min()), float(U.max()), step, device=device)
        cv = torch.arange(float(V.min()), float(V.max()), step, device=device)
        cand = torch.cartesian_prod(cu, cv, z_vals)
        n_total += len(cand)
        for chunk in cand.split(2048):
            u = U[None] - chunk[:, :1]
            v = (V[None] - chunk[:, 1:2]).abs()
            w = W[None] - chunk[:, 2:]
            slab = (v <= PAD_HALF_V + 0.0015) & (w >= FINGERTIP_W) & (w <= FINGER_TOP_W)
            pad = slab & (v <= PAD_HALF_V) & (w.abs() <= PAD_HALF_W)
            hand = (u.abs() <= HAND_HALF_U) & (v <= HAND_HALF_V) & (w > FINGER_TOP_W)
            inf = torch.tensor(float("inf"), device=device)
            s_max, s_min = torch.where(slab, u, -inf).amax(1), torch.where(slab, u, inf).amin(1)
            p_max, p_min = torch.where(pad, u, -inf).amax(1), torch.where(pad, u, inf).amin(1)
            ok = (
                ~hand.any(1)
                & (s_max <= MAX_HALF_OPEN) & (s_min >= -MAX_HALF_OPEN)
                & (p_max >= s_max - 0.002) & (p_min <= s_min + 0.002)
                & (p_max > 0.002) & (p_min < -0.002)
            )
            if not ok.any():
                continue
            # mean outward normal of the points each pad touches (within 2 mm of the outermost one)
            near_p = (pad & (u >= p_max[:, None] - 0.002)).float()
            near_n = (pad & (u <= p_min[:, None] + 0.002)).float()
            np_cnt, nn_cnt = near_p.sum(1).clamp(min=1), near_n.sum(1).clamp(min=1)
            cos_p, cos_n = (near_p @ Nd) / np_cnt, -(near_n @ Nd) / nn_cnt
            nz_sum = (near_p @ N[:, 2]) / np_cnt + (near_n @ N[:, 2]) / nn_cnt
            ok &= (cos_p >= cos_max) & (cos_n >= cos_max) & (nz_sum <= MAX_NORMAL_Z_SUM)
            n_feasible += int(ok.sum())
            if not ok.any():
                continue
            sel = chunk[ok]
            feas_c.append(torch.cat([sel[:, :1] * d[:2] + sel[:, 1:2] * e[:2], sel[:, 2:]], 1))
            feas_d.append(d.expand(len(sel), 3))
            off_v = ((com @ e) - chunk[:, 1]).abs()
            off_u = ((com @ d) - chunk[:, 0]).abs()
            score = off_v + 0.5 * (p_max + p_min).abs() + 0.1 * off_u
            score = score + 0.02 * (2 - cos_p - cos_n) + 0.05 * nz_sum.clamp(min=0)
            score = torch.where(ok, score, inf)
            i = int(score.argmin())
            if best is None or float(score[i]) < best["score"]:
                c = chunk[i, 0] * d + chunk[i, 1] * e
                c[2] = chunk[i, 2]
                best = {
                    "score": float(score[i]),
                    "center": c.tolist(),
                    "closing_dir": d.tolist(),
                    "width": float(p_max[i] - p_min[i]),
                    "com_offset_along_pad": float(off_v[i]),
                    "com_offset_along_closing": float(off_u[i]),
                    "contact_normal_angles_deg": [float(np.degrees(np.arccos(min(1.0, float(x))))) for x in (cos_p[i], cos_n[i])],
                    "contact_normal_z_sum": float(nz_sum[i]),
                }
    candidates = None
    if feas_c:
        c, d = torch.cat(feas_c), torch.cat(feas_d)
        g = torch.Generator(device=device).manual_seed(0)
        idx = torch.randint(len(c), (N_GRASP_CANDIDATES,), generator=g, device=device) if len(c) < N_GRASP_CANDIDATES \
            else torch.randperm(len(c), generator=g, device=device)[:N_GRASP_CANDIDATES]
        candidates = {"center": c[idx].cpu().numpy(), "closing_dir": d[idx].cpu().numpy()}
    return best, n_feasible / max(n_total, 1), candidates


# ---------------------------------------------------------------- asset


def yaw_matrix(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def build_token_cache(model, mesh, rest_rotations, device, n_points=4096, seed=0, yaw_step_deg=YAW_STEP_DEG):
    """(n_poses, n_yaws, P, TOKEN_DIM) SuperDec tokens of the cloud at each reset orientation Rz(yaw) R_pose,
    in the world-aligned frame centred on frame O (add the object's position for world coordinates)."""
    yaws = np.deg2rad(np.arange(0.0, 360.0, yaw_step_deg))
    out = []
    for k, R_pose in enumerate(rest_rotations):
        clouds = []
        for j, yaw in enumerate(yaws):
            pts = trimesh.sample.sample_surface(mesh, n_points, seed=seed + 1000 * k + j)[0]
            clouds.append(pts @ (yaw_matrix(yaw) @ R_pose).T)
        t = superdec_decompose(model, np.stack(clouds), device)
        n = len(yaws)
        out.append(np.concatenate([
            t["scale"], t["shape"], t["rotate"].reshape(n, -1, 9), t["trans"], t["exist"][..., None],
        ], -1))
    return np.stack(out).astype(np.float32), yaws


def prepare_asset(ply_path, out_dir, device="cuda", pitch=0.0015, n_points=4096, seed=0, min_pose_prob=0.01):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = trimesh.load(ply_path, force="mesh")
    raw.apply_scale(1e-3)
    mesh = repair_mesh(raw, pitch)

    # SuperDec on the model as given, read as world z-up; frame O = volume centroid of the union
    cloud = trimesh.sample.sample_surface(mesh, n_points, seed=seed)[0]
    model = load_superdec(device)
    tokens = {k: v[0] for k, v in superdec_decompose(model, cloud[None], device).items()}
    keep = tokens["exist"] > 0.5
    lo, hi = mesh.bounds - 0.01, mesh.bounds + 0.01
    g = 0.001
    grid = np.stack(np.meshgrid(*[np.arange(a, b, g) for a, b in zip(lo[0], hi[1])], indexing="ij"), -1).reshape(-1, 3)
    in_sq = superquadric_inside(grid, *(tokens[k][keep] for k in ("scale", "shape", "rotate", "trans")))
    vox = mesh.voxelized(pitch).fill()
    in_mesh = vox.is_filled(grid)
    frame_o = grid[in_sq].mean(0)
    sq_union = {
        "n_primitives": int(keep.sum()),
        "volume_m3": float(in_sq.sum() * g**3),
        "iou_vs_mesh": float((in_sq & in_mesh).sum() / (in_sq | in_mesh).sum()),
        "frame_o_to_mesh_centroid_mm": float(1e3 * np.linalg.norm(mesh.center_mass - frame_o)),
    }

    mesh.apply_translation(-frame_o)
    tokens["trans"] = tokens["trans"] - frame_o
    com = mesh.center_mass  # uniform density, frame O

    transforms, probs = trimesh.poses.compute_stable_poses(mesh, center_mass=com, threshold=min_pose_prob)
    surface, face_idx = trimesh.sample.sample_surface(mesh, 20000, seed=seed)
    normals = mesh.face_normals[face_idx]
    poses, grasp_c, grasp_d = [], [], []
    for T, p in zip(transforms, probs):
        if p < min_pose_prob:
            continue
        rest = surface @ T[:3, :3].T + T[:3, 3]
        grasp, frac, cands = topdown_grasp(rest, normals @ T[:3, :3].T, T[:3, :3] @ com + T[:3, 3], device)
        R, t = T[:3, :3], T[:3, 3]
        if grasp is not None:
            # store the grasp in frame O so it can follow the object's pose
            grasp["center_O"] = (R.T @ (np.array(grasp.pop("center")) - t)).tolist()
            grasp["closing_dir_O"] = (R.T @ np.array(grasp.pop("closing_dir"))).tolist()
            grasp_c.append((cands["center"] - t) @ R)
            grasp_d.append(cands["closing_dir"] @ R)
        else:
            grasp_c.append(np.full((N_GRASP_CANDIDATES, 3), np.nan))
            grasp_d.append(np.full((N_GRASP_CANDIDATES, 3), np.nan))
        poses.append({
            "T": T.tolist(), "prob": float(p), "height": float(rest[:, 2].max()),
            "grasp": grasp, "feasible_fraction": frac,
        })

    rest_rotations = [np.array(p["T"])[:3, :3] for p in poses]
    token_cache, yaws = build_token_cache(model, mesh, rest_rotations, device, n_points, seed)
    np.savez_compressed(out_dir / "tokens.npz", tokens=token_cache, yaws=yaws)
    np.savez_compressed(out_dir / "grasps.npz", center_O=np.stack(grasp_c), closing_dir_O=np.stack(grasp_d))
    n_prim = (token_cache[..., -1] > 0.5).sum(-1)

    mesh.export(out_dir / "mesh.obj")
    asset = {
        "source": str(ply_path),
        "voxel_pitch": pitch,
        "frame_o_in_model": frame_o.tolist(),
        "extents": mesh.extents.tolist(),
        "volume_m3": float(mesh.volume),
        "com_O": com.tolist(),
        "superdec": {
            "checkpoint": str(SUPERDEC_CKPT), "z_up": True, "lm": False, "n_points": n_points, "seed": seed,
            **{k: v.tolist() for k, v in tokens.items()},
        },
        "sq_union": sq_union,
        "token_cache": {
            "yaw_step_deg": YAW_STEP_DEG,
            "n_primitives_per_pose_min_mean_max": [[int(n.min()), round(float(n.mean()), 2), int(n.max())] for n in n_prim],
        },
        "stable_poses": poses,
    }
    (out_dir / "asset.json").write_text(json.dumps(asset, indent=1))
    return mesh, asset


def load_asset(asset_dir):
    asset_dir = Path(asset_dir)
    return asset_dir / "mesh.obj", json.loads((asset_dir / "asset.json").read_text())
