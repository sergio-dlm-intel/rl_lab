"""
Rotations in torch, batched over leading dims. Quaternions are (w, x, y, z), scalar first, everywhere in rl_lab;
convert other sources at their boundary (xyzw_to_wxyz, e.g. MimicGen's `obs/object`).

Pure torch on purpose: Genesis's gu.transform_quat_by_quat gave run-to-run differences (~1e-8) on identical inputs,
which breaks the frozen evaluation's bit-exact repeatability.
"""

import torch


def xyzw_to_wxyz(q):
    return q.roll(1, -1)


def quat_mul(a, b):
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


def quat_conj(q):
    return q * q.new_tensor([1.0, -1.0, -1.0, -1.0])


def quat_rotate(q, v):
    """Rotate vectors v (..., 3) by unit quaternions q (..., 4)."""
    return quat_mul(quat_mul(q, torch.cat([torch.zeros_like(v[..., :1]), v], -1)), quat_conj(q))[..., 1:]


def quat_angle(a, b):
    """Angle (rad) of the rotation between unit quaternions a and b, in [0, pi]."""
    return 2 * torch.acos((a * b).sum(-1).abs().clamp(max=1.0))


def yaw_quat(yaw):
    """Rotation by yaw (rad) about world z."""
    z = torch.zeros_like(yaw)
    return torch.stack([torch.cos(yaw / 2), z, z, torch.sin(yaw / 2)], -1)


def quat_to_matrix(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ],
        -1,
    ).unflatten(-1, (3, 3))


def matrix_to_quat(R):
    """Unit quaternion (w >= 0) of rotation matrices R (..., 3, 3), from the best-conditioned of four candidates."""
    m = R.flatten(-2)
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = m.unbind(-1)
    candidates = torch.stack(
        [
            torch.stack([1 + m00 + m11 + m22, m21 - m12, m02 - m20, m10 - m01], -1),
            torch.stack([m21 - m12, 1 + m00 - m11 - m22, m01 + m10, m02 + m20], -1),
            torch.stack([m02 - m20, m01 + m10, 1 - m00 + m11 - m22, m12 + m21], -1),
            torch.stack([m10 - m01, m02 + m20, m12 + m21, 1 - m00 - m11 + m22], -1),
        ],
        -2,
    )
    best = candidates.gather(-2, candidates.diagonal(dim1=-2, dim2=-1).argmax(-1)[..., None, None].expand(*m.shape[:-1], 1, 4))
    q = torch.nn.functional.normalize(best[..., 0, :], dim=-1)
    return torch.where(q[..., :1] < 0, -q, q)


def matrix_to_rot6d(R):
    """Continuous 6-D rotation representation (Zhou et al. 2019): the first two columns of R."""
    return R[..., :2].transpose(-1, -2).flatten(-2)


def rot6d_to_matrix(d6):
    """Gram-Schmidt on the two 3-vectors of d6 (..., 6); exact inverse of matrix_to_rot6d on rotations."""
    a, b = d6[..., :3], d6[..., 3:]
    x = torch.nn.functional.normalize(a, dim=-1)
    y = torch.nn.functional.normalize(b - (x * b).sum(-1, keepdim=True) * x, dim=-1)
    return torch.stack([x, y, torch.cross(x, y, dim=-1)], -1)
