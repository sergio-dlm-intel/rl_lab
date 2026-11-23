"""
Single-object shape and pose fitting from a segmented point cloud (episode reset).

Superquadric convention (SuperDec): a world point p maps to the primitive frame as
x = R^T (p - t); semi-axes a = scale (3,), exponents shape = (eps1, eps2), eps1
for z and eps2 for the xy-plane:
    F(x) = ((|x|/a1)^(2/eps2) + (|y|/a2)^(2/eps2))^(eps2/eps1) + (|z|/a3)^(2/eps1)
F < 1 inside, F = 1 on the surface.

Every fitter takes a list of (n_i, 3) world clouds (z-up) and returns world-frame
tensors: scale (B,3), shape (B,2) or None for a box, R (B,3,3), t (B,3).
  SuperDecFitter    pretrained SuperDec on the normalised, resampled cloud (+ optional LM)
  fit_superquadric  direct single-superquadric fit on radial distance, multi-start Adam
  fit_obb           minimal-volume oriented bounding box
"""

from pathlib import Path

import numpy as np
import open3d as o3d
import torch
from mani_skill.utils.geometry.rotation_conversions import quaternion_to_matrix

# SuperDec was trained y-up (ShapeNet); rotate -90 deg about x to go from z-up.
Z_UP_TO_Y_UP = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
SHAPE_MIN, SHAPE_RANGE = 0.1, 1.8  # SuperDec's exponent range


def superquadric_log_f(x, scale, shape):
    """log F of points x (..., N, 3) in the primitive frame; scale (..., 3), shape (..., 2)."""
    lx = torch.log(x.abs().clamp_min(1e-9) / scale[..., None, :])
    e1, e2 = shape[..., 0, None], shape[..., 1, None]
    xy = torch.logaddexp(2 / e2 * lx[..., 0], 2 / e2 * lx[..., 1])
    return torch.logaddexp(e2 / e1 * xy, 2 / e1 * lx[..., 2])


def superquadric_radial_distance(x, scale, shape):
    """Radial (Solina-Bajcsy) distance of x (..., N, 3) to the surface."""
    e1 = shape[..., 0, None]
    return x.norm(dim=-1) * (1 - torch.exp(-e1 / 2 * superquadric_log_f(x, scale, shape))).abs()


def normalize_cloud(points):
    """SuperDec normalisation: centre on the mean, divide by 2 x max |coordinate|."""
    center = points.mean(0)
    scale = 2 * (points - center).abs().max()
    return (points - center) / scale, center, scale


def resample(points, n, generator):
    replace = points.shape[0] < n
    if replace:
        idx = torch.randint(points.shape[0], (n,), generator=generator, device=generator.device)
    else:
        idx = torch.randperm(points.shape[0], generator=generator, device=generator.device)[:n]
    return points[idx.to(points.device)]


class SuperDecFitter:
    def __init__(self, checkpoint_dir, device, n_points=4096, lm=False, seed=0):
        from omegaconf import OmegaConf
        from superdec.superdec import SuperDec

        checkpoint_dir = Path(checkpoint_dir)
        cfg = OmegaConf.load(checkpoint_dir / "config.yaml")
        self.model = SuperDec(cfg.superdec).to(device).eval()
        state = torch.load(checkpoint_dir / "ckpt.pt", map_location=device, weights_only=False)
        self.model.load_state_dict(state["model_state_dict"])
        self.lm = None
        if lm:
            from superdec.lm_optimization.lm_optimizer import LMOptimizer
            self.lm = LMOptimizer()
        self.device = device
        self.n_points = n_points
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.to_y_up = Z_UP_TO_Y_UP.to(device)

    @torch.no_grad()
    def fit(self, clouds):
        xs, centers, scales = [], [], []
        for pts in clouds:
            p = resample(pts.to(self.device) @ self.to_y_up.T, self.n_points, self.generator)
            x, c, s = normalize_cloud(p)
            xs.append(x)
            centers.append(c)
            scales.append(s)
        x = torch.stack(xs)
        center, norm = torch.stack(centers), torch.stack(scales)

        out = self.model(x)
        if self.lm is not None:
            out = self.lm(out, x)

        # The cube is the existing primitive that explains most points.
        mass = out["assign_matrix"].sum(1)
        exist = out["exist"][..., 0] > 0.5
        k = torch.where(exist.any(1, keepdim=True), torch.where(exist, mass, -1.0), mass).argmax(1)
        b = torch.arange(x.shape[0], device=self.device)
        to_z_up = self.to_y_up.T
        return dict(
            scale=out["scale"][b, k] * norm[:, None],
            shape=out["shape"][b, k],
            R=to_z_up @ out["rotate"][b, k],
            t=(out["trans"][b, k] * norm[:, None] + center) @ to_z_up.T,
            n_primitives=exist.sum(1)
        )

def fit_superquadric(clouds, device, n_starts=16, iters=300, lr=0.02, volume_weight=1e-3, seed=0):
    """Multi-start fit of one superquadric per cloud; volume_weight breaks the partial-view size ambiguity."""
    B = len(clouds)
    n_max = max(p.shape[0] for p in clouds)
    x = torch.zeros(B, n_max, 3, device=device)
    valid = torch.zeros(B, n_max, dtype=torch.bool, device=device)
    centers, norms = [], []
    for i, pts in enumerate(clouds):
        xi, c, s = normalize_cloud(pts.to(device))
        x[i, : len(xi)] = xi
        valid[i, : len(xi)] = True
        centers.append(c)
        norms.append(s)
    center, norm = torch.stack(centers), torch.stack(norms)

    g = torch.Generator(device=device).manual_seed(seed)
    quat = torch.randn(B, n_starts, 4, generator=g, device=device)
    quat[:, 0] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device)
    quat.requires_grad_(True)
    t = torch.zeros(B, n_starts, 3, device=device, requires_grad=True)
    log_a = torch.full((B, n_starts, 3), float(np.log(0.3)), device=device, requires_grad=True)
    raw_shape = torch.zeros(B, n_starts, 2, device=device, requires_grad=True)
    opt = torch.optim.Adam([quat, t, log_a, raw_shape], lr=lr)
    w = valid[:, None].float() / valid.sum(1)[:, None, None]

    def loss_fn():
        R = quaternion_to_matrix(torch.nn.functional.normalize(quat, dim=-1))
        local = torch.einsum("bkji,bknj->bkni", R, x[:, None] - t[..., None, :])
        a = log_a.exp()
        shape = SHAPE_MIN + SHAPE_RANGE * torch.sigmoid(raw_shape)
        d = superquadric_radial_distance(local, a, shape)
        return (d.square() * w).sum(-1) + volume_weight * a.prod(-1)

    for _ in range(iters):
        opt.zero_grad()
        loss_fn().sum().backward()
        opt.step()

    with torch.no_grad():
        best = loss_fn().argmin(1)
        b = torch.arange(B, device=device)
        R = quaternion_to_matrix(torch.nn.functional.normalize(quat[b, best], dim=-1))
        return dict(
            scale=log_a[b, best].exp() * norm[:, None],
            shape=SHAPE_MIN + SHAPE_RANGE * torch.sigmoid(raw_shape[b, best]),
            R=R,
            t=t[b, best] * norm[:, None] + center,
        )


def fit_obb(clouds, device):
    scale, R, t = [], [], []
    for pts in clouds:
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts.cpu().double().numpy()))
        box = pcd.get_minimal_oriented_bounding_box(robust=True)
        if not np.any(box.extent):
            # open3d 0.19 sometimes returns an all-zero minimal box; fall back to the PCA box.
            box = pcd.get_oriented_bounding_box(robust=True)
        scale.append(np.asarray(box.extent) / 2)
        R.append(np.asarray(box.R))
        t.append(np.asarray(box.center))
    return dict(
        scale=torch.as_tensor(np.stack(scale), dtype=torch.float32, device=device),
        shape=None,
        R=torch.as_tensor(np.stack(R), dtype=torch.float32, device=device),
        t=torch.as_tensor(np.stack(t), dtype=torch.float32, device=device),
    )
