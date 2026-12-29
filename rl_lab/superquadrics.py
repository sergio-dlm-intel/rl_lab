"""
Superquadrics and Object tokens (GLOSSARY.md), in torch, batched over leading dims.

An Object token is 18 numbers: scale (3, semi-axes in m), shape (2, exponents e1 e2), rotation (9, row-major R),
translation (3, centre t), existence probability (1). SuperDec's convention: a point p is x = R^T (p - t) in the
superquadric's frame, and inside where
    F(x) = ((|x|/a1)^(2/e2) + (|y|/a2)^(2/e2))^(e2/e1) + (|z|/a3)^(2/e1) < 1.
A Ghost slot is a token with existence <= GHOST_THRESHOLD; it is not part of the object's shape.
"""

from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

TOKEN_DIM = 18
SCALE, SHAPE, ROTATION, TRANSLATION, EXIST = slice(0, 3), slice(3, 5), slice(5, 14), slice(14, 17), 17
GHOST_THRESHOLD = 0.5
MIN_SHAPE_EXPONENT = 0.1  # SuperDec's shape head is 0.1 + 1.8 sigmoid(.), so no decomposition is squarer than this

SUPERDEC_CKPT = Path(__file__).resolve().parents[2] / "super_dec" / "checkpoints" / "normalized"
# SuperDec was trained y-up (ShapeNet); rotate -90 deg about x to go from z-up.
Z_UP_TO_Y_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


class Superquadrics(NamedTuple):
    scale: torch.Tensor  # (..., P, 3)
    shape: torch.Tensor  # (..., P, 2)
    rotation: torch.Tensor  # (..., P, 3, 3)
    translation: torch.Tensor  # (..., P, 3)
    exist: torch.Tensor  # (..., P)


def pack(sq: Superquadrics) -> torch.Tensor:
    """Superquadrics -> Object tokens (..., P, 18)."""
    return torch.cat([sq.scale, sq.shape, sq.rotation.flatten(-2), sq.translation, sq.exist[..., None]], -1)


def unpack(tokens: torch.Tensor) -> Superquadrics:
    return Superquadrics(
        tokens[..., SCALE],
        tokens[..., SHAPE],
        tokens[..., ROTATION].unflatten(-1, (3, 3)),
        tokens[..., TRANSLATION],
        tokens[..., EXIST],
    )


def real_mask(tokens: torch.Tensor) -> torch.Tensor:
    """(..., P) True for real slots, False for Ghost slots."""
    return tokens[..., EXIST] > GHOST_THRESHOLD


def transform(tokens: torch.Tensor, R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Move token sets (..., P, 18) by the rigid motion p -> R p + t, with R (..., 3, 3) and t (..., 3)."""
    R = R[..., None, :, :]
    rot = R @ tokens[..., ROTATION].unflatten(-1, (3, 3))
    trans = (R @ tokens[..., TRANSLATION, None])[..., 0] + t[..., None, :]
    return torch.cat([tokens[..., :ROTATION.start], rot.flatten(-2), trans, tokens[..., EXIST:]], -1)


def _log_f(x, scale, shape):
    """log F(x) for points x (..., P, 3) already in each superquadric's frame."""
    lx = torch.log(x.abs().clamp_min(1e-9) / scale)
    e1, e2 = shape[..., 0], shape[..., 1]
    xy = torch.logaddexp(2 / e2 * lx[..., 0], 2 / e2 * lx[..., 1])
    return torch.logaddexp(e2 / e1 * xy, 2 / e1 * lx[..., 2])


def _local(points, sq: Superquadrics):
    """Points (..., 3) in each superquadric's frame: (..., P, 3)."""
    return torch.einsum("...pji,...pj->...pi", sq.rotation, points[..., None, :] - sq.translation)


def radial_distance(points: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """(..., P) radial distance of points (..., 3) to each superquadric's surface (ghosts included)."""
    sq = unpack(tokens)
    x = _local(points, sq)
    return x.norm(dim=-1) * (1 - torch.exp(-sq.shape[..., 0] / 2 * _log_f(x, sq.scale, sq.shape))).abs()


def surface_distance(points: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """(...,) radial distance of points (..., 3) to the nearest real superquadric (inf if there is none)."""
    d = radial_distance(points, tokens)
    return torch.where(real_mask(tokens), d, torch.full_like(d, float("inf"))).amin(-1)


def inside(points: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """(...,) whether points (..., 3) are inside the union of the real superquadrics."""
    sq = unpack(tokens)
    return ((_log_f(_local(points, sq), sq.scale, sq.shape) < 0) & real_mask(tokens)).any(-1)


def volume_centroid(tokens: torch.Tensor, grid_step: float = 0.001) -> torch.Tensor:
    """Volume centroid of the union of real superquadrics: mean position of points inside."""
    sq = unpack(tokens)
    mask = real_mask(tokens)
    real_t = sq.translation[mask]
    real_s = sq.scale[mask]
    lo = (real_t - real_s).amin(0) - 0.01
    hi = (real_t + real_s).amax(0) + 0.01
    axes = [torch.arange(float(lo[i]), float(hi[i]), grid_step) for i in range(3)]
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    in_union = inside(grid, tokens)
    return grid[in_union].mean(0)


def primitive(kind: str, size, R=None, t=None, exponent: float = MIN_SHAPE_EXPONENT) -> torch.Tensor:
    """
    One Object token (18,) for a MuJoCo primitive geom: size as in MJCF ("box": half-sizes, "cylinder": radius and
    half-height along local z, "sphere": radius, "ellipsoid": semi-axes), pose R (3, 3), t (3,). Boxes and cylinder
    edges are only as sharp as `exponent`, by default SuperDec's squarest.
    """
    size = torch.as_tensor(size, dtype=torch.float32).flatten()
    if kind == "box":
        scale, shape = size, (exponent, exponent)
    elif kind == "cylinder":
        scale, shape = torch.stack([size[0], size[0], size[1]]), (exponent, 1.0)
    elif kind == "capsule":
        # 3 tokens: cylinder trunk + 2 hemisphere caps (spheres at the cap centres).
        R = torch.eye(3) if R is None else torch.as_tensor(R, dtype=torch.float32)
        t = torch.zeros(3) if t is None else torch.as_tensor(t, dtype=torch.float32)
        r, h = size[0], size[1]
        trunk = pack(Superquadrics(
            torch.stack([r, r, h]), torch.tensor([exponent, 1.0]), R, t, torch.tensor(1.0)))
        cap_top = pack(Superquadrics(
            r.expand(3), torch.tensor([1.0, 1.0]), R, t + R[:, 2] * h, torch.tensor(1.0)))
        cap_bot = pack(Superquadrics(
            r.expand(3), torch.tensor([1.0, 1.0]), R, t - R[:, 2] * h, torch.tensor(1.0)))
        return torch.stack([trunk, cap_top, cap_bot])
    elif kind == "sphere":
        scale, shape = size[:1].expand(3), (1.0, 1.0)
    elif kind == "ellipsoid":
        scale, shape = size, (1.0, 1.0)
    else:
        raise ValueError(f"{kind!r} has no superquadric form")
    R = torch.eye(3) if R is None else torch.as_tensor(R, dtype=torch.float32)
    t = torch.zeros(3) if t is None else torch.as_tensor(t, dtype=torch.float32)
    return pack(Superquadrics(scale, torch.tensor(shape), R, t, torch.tensor(1.0)))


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
    """World z-up clouds (B, N, 3) -> numpy Superquadrics in the same frame (float64)."""
    pts = clouds @ Z_UP_TO_Y_UP.T
    center = pts.mean(1, keepdims=True)
    norm = 2 * np.abs(pts - center).max(axis=(1, 2), keepdims=True)
    out = model(torch.as_tensor((pts - center) / norm, dtype=torch.float32, device=device))
    out = {k: v.cpu().numpy().astype(np.float64) for k, v in out.items() if isinstance(v, torch.Tensor)}
    return Superquadrics(
        scale=out["scale"] * norm,
        shape=out["shape"],
        rotation=Z_UP_TO_Y_UP.T @ out["rotate"],
        translation=(out["trans"] * norm + center) @ Z_UP_TO_Y_UP,
        exist=out["exist"][..., 0],
    )
