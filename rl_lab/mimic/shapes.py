"""Per-object Shape context for MimicGen tasks (GLOSSARY.md, ADR 0003, ticket #6).

Shape context = Object tokens in an Object frame (origin at the volume centroid of the SQ union,
axes aligned with the world at reset). Two sources:

  exact:    primitive geoms (box, cylinder, capsule) converted to Object tokens, adjacent boxes merged.
  superdec: 16 Object tokens from SuperDec on dense mesh samples, Ghost slots masked.
"""

from typing import NamedTuple

import mujoco
import numpy as np
import torch

from rl_lab import superquadrics as sqm

GEOM_KINDS = {
    int(mujoco.mjtGeom.mjGEOM_BOX): "box",
    int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder",
    int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule",
    int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
    int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): "ellipsoid",
}

# Two boxes are adjacent if the gap between their touching faces is below this.
MERGE_TOL = 1e-4  # metres


class ShapeContext(NamedTuple):
    """Shape context for one object: tokens in the Object frame, plus the frame origin in body coords."""
    tokens: np.ndarray  # (P, 18) Object tokens in the Object frame
    frame_origin: np.ndarray  # (3,) Object frame origin in body coordinates


def _geom_rotation(model: mujoco.MjModel, geom_id: int) -> np.ndarray:
    """(3, 3) rotation from MuJoCo's geom quaternion (wxyz)."""
    q = model.geom_quat[geom_id]
    R = np.empty(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def _geom_token(model: mujoco.MjModel, geom_id: int) -> torch.Tensor:
    """Convert one MuJoCo geom to Object token(s), in the body frame. Returns (P, 18)."""
    gtype = int(model.geom_type[geom_id])
    kind = GEOM_KINDS.get(gtype)
    if kind is None:
        raise ValueError(f"geom {model.geom(geom_id).name!r} has unsupported type {gtype}")
    size = model.geom_size[geom_id]
    R = _geom_rotation(model, geom_id)
    t = model.geom_pos[geom_id].copy()
    tok = sqm.primitive(kind, size, R=R, t=t)
    return tok if tok.dim() == 2 else tok.unsqueeze(0)


def _can_merge(a_half, a_pos, b_half, b_pos, axis: int) -> bool:
    """True if box a and box b are adjacent along `axis` and share the same cross-section."""
    other = [i for i in range(3) if i != axis]
    if not all(abs(a_half[i] - b_half[i]) < MERGE_TOL for i in other):
        return False
    if not all(abs(a_pos[i] - b_pos[i]) < MERGE_TOL for i in other):
        return False
    gap = abs(a_pos[axis] - b_pos[axis]) - (a_half[axis] + b_half[axis])
    return gap < MERGE_TOL


def _merge_boxes(halfs: list[np.ndarray], positions: list[np.ndarray]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Greedily merge axis-aligned boxes that share a face. Returns the merged halfs and positions."""
    merged = True
    while merged:
        merged = False
        for i in range(len(halfs)):
            for j in range(i + 1, len(halfs)):
                for axis in range(3):
                    if _can_merge(halfs[i], positions[i], halfs[j], positions[j], axis):
                        new_lo = min(positions[i][axis] - halfs[i][axis],
                                     positions[j][axis] - halfs[j][axis])
                        new_hi = max(positions[i][axis] + halfs[i][axis],
                                     positions[j][axis] + halfs[j][axis])
                        new_half = halfs[i].copy()
                        new_half[axis] = (new_hi - new_lo) / 2
                        new_pos = positions[i].copy()
                        new_pos[axis] = (new_lo + new_hi) / 2
                        halfs[i], positions[i] = new_half, new_pos
                        halfs.pop(j)
                        positions.pop(j)
                        merged = True
                        break
                    if merged:
                        break
                if merged:
                    break
            if merged:
                break
    return halfs, positions


def body_tokens(model: mujoco.MjModel, body_id: int) -> torch.Tensor:
    """Object tokens (P, 18) for a body's geoms in the body frame, with adjacent boxes merged."""
    geom_ids = [i for i in range(model.ngeom) if model.geom_bodyid[i] == body_id]
    if not geom_ids:
        raise ValueError(f"body {model.body(body_id).name!r} has no geoms")

    # Separate axis-aligned boxes (identity rotation) from other geoms.
    aa_box_halfs, aa_box_positions = [], []
    other_tokens = []
    for gid in geom_ids:
        gtype = int(model.geom_type[gid])
        R = _geom_rotation(model, gid)
        is_aa = np.allclose(R, np.eye(3), atol=1e-6)
        if gtype == int(mujoco.mjtGeom.mjGEOM_BOX) and is_aa:
            aa_box_halfs.append(model.geom_size[gid].copy())
            aa_box_positions.append(model.geom_pos[gid].copy())
        else:
            other_tokens.append(_geom_token(model, gid))

    if aa_box_halfs:
        aa_box_halfs, aa_box_positions = _merge_boxes(aa_box_halfs, aa_box_positions)
        for half, pos in zip(aa_box_halfs, aa_box_positions):
            other_tokens.append(sqm.primitive("box", half, t=pos).unsqueeze(0))

    return torch.cat(other_tokens, dim=0)


def exact_shape_context(model: mujoco.MjModel, body_id: int) -> ShapeContext:
    """Shape context from exact primitive conversion, in the Object frame."""
    tokens = body_tokens(model, body_id)
    origin = sqm.volume_centroid(tokens).numpy()
    # Re-centre tokens to the Object frame
    centred = tokens.clone()
    centred[..., sqm.TRANSLATION] -= torch.as_tensor(origin, dtype=torch.float32)
    return ShapeContext(centred.numpy(), origin)


def superdec_shape_context(model: mujoco.MjModel, body_id: int, superdec_model,
                           device, n_points: int = 4096, seed: int = 0) -> ShapeContext:
    """Shape context from SuperDec on the body's geom meshes, Ghost slots masked, in the Object frame."""
    import trimesh

    geom_ids = [i for i in range(model.ngeom) if model.geom_bodyid[i] == body_id]
    meshes = []
    for gid in geom_ids:
        gtype = int(model.geom_type[gid])
        size = model.geom_size[gid]
        R = _geom_rotation(model, gid)
        t = model.geom_pos[gid]
        kind = GEOM_KINDS.get(gtype)
        if kind == "box":
            m = trimesh.creation.box(extents=2 * size)
        elif kind == "cylinder":
            m = trimesh.creation.cylinder(radius=float(size[0]), height=2 * float(size[1]))
        elif kind == "capsule":
            m = trimesh.creation.capsule(radius=float(size[0]), height=2 * float(size[1]))
        elif kind == "sphere":
            m = trimesh.creation.icosphere(radius=float(size[0]))
        elif kind == "ellipsoid":
            m = trimesh.creation.icosphere(radius=1.0)
            m.apply_transform(np.diag([*size, 1.0]))
        else:
            raise ValueError(f"geom {model.geom(gid).name!r} has unsupported type {gtype}")
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = t
        m.apply_transform(T)
        meshes.append(m)

    combined = trimesh.util.concatenate(meshes)
    cloud = trimesh.sample.sample_surface(combined, n_points, seed=seed)[0]
    sq = sqm.superdec_decompose(superdec_model, cloud[None], device)
    tokens = sqm.pack(sqm.Superquadrics(*(torch.as_tensor(v[0], dtype=torch.float32) for v in sq)))

    # Mask Ghost slots
    mask = sqm.real_mask(tokens)
    tokens[~mask, sqm.EXIST] = 0.0

    origin = sqm.volume_centroid(tokens).numpy()
    tokens[..., sqm.TRANSLATION] -= torch.as_tensor(origin, dtype=torch.float32)
    return ShapeContext(tokens.numpy(), origin)


def build_shape_contexts(
    model: mujoco.MjModel,
    body_names: list[str],
    superdec_model=None,
    device=None,
    n_points: int = 4096,
    seed: int = 0,
) -> dict[str, dict[str, ShapeContext]]:
    """Build exact and (optionally) SuperDec Shape contexts for the given bodies.

    Returns {"exact": {name: ShapeContext}, "superdec": {name: ShapeContext}}.
    The "superdec" key is present only if superdec_model is not None.
    """
    result: dict[str, dict[str, ShapeContext]] = {"exact": {}}
    for name in body_names:
        bid = model.body(name).id
        result["exact"][name] = exact_shape_context(model, bid)
    if superdec_model is not None:
        result["superdec"] = {}
        for name in body_names:
            bid = model.body(name).id
            result["superdec"][name] = superdec_shape_context(
                model, bid, superdec_model, device, n_points, seed)
    return result
