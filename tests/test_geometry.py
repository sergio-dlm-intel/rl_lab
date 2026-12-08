import math

import pytest
import torch

from rl_lab.geometry import (
    matrix_to_quat,
    matrix_to_rot6d,
    quat_angle,
    quat_conj,
    quat_mul,
    quat_rotate,
    quat_to_matrix,
    rot6d_to_matrix,
    xyzw_to_wxyz,
    yaw_quat,
)


def random_quats(n, seed=0):
    q = torch.randn(n, 4, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    q = q / q.norm(dim=-1, keepdim=True)
    return torch.where(q[:, :1] < 0, -q, q)


def test_yaw_quat_is_rotation_about_z():
    R = quat_to_matrix(yaw_quat(torch.tensor(math.pi / 2, dtype=torch.float64)))
    expected = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    torch.testing.assert_close(R, expected)


def test_quat_mul_composes_like_matrices():
    a, b = random_quats(64, 1), random_quats(64, 2)
    torch.testing.assert_close(quat_to_matrix(quat_mul(a, b)), quat_to_matrix(a) @ quat_to_matrix(b))


def test_quat_rotate_matches_matrix():
    q = random_quats(64)
    v = torch.randn(64, 3, dtype=torch.float64)
    torch.testing.assert_close(quat_rotate(q, v), (quat_to_matrix(q) @ v[..., None])[..., 0])


def test_quat_conj_inverts():
    q = random_quats(64)
    identity = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64).expand(64, 4)
    torch.testing.assert_close(quat_mul(q, quat_conj(q)), identity)


@pytest.mark.parametrize("angle", [0.0, 0.3, math.pi / 2, math.pi - 1e-3, math.pi])
def test_matrix_to_quat_round_trip(angle):
    axes = torch.nn.functional.normalize(torch.randn(16, 3, dtype=torch.float64), dim=-1)
    q = torch.cat([torch.full((16, 1), math.cos(angle / 2), dtype=torch.float64), math.sin(angle / 2) * axes], -1)
    q = torch.where(q[:, :1] < 0, -q, q)
    q_back = matrix_to_quat(quat_to_matrix(q))
    # q and -q are the same rotation; at exactly pi, w = 0 and either sign is valid
    torch.testing.assert_close(quat_angle(q_back, q), torch.zeros(16, dtype=torch.float64), atol=1e-6, rtol=0)


def test_quat_angle():
    a = yaw_quat(torch.tensor(0.2, dtype=torch.float64))
    b = yaw_quat(torch.tensor(0.9, dtype=torch.float64))
    torch.testing.assert_close(quat_angle(a, b), torch.tensor(0.7, dtype=torch.float64))
    torch.testing.assert_close(quat_angle(a, -a), torch.tensor(0.0, dtype=torch.float64), atol=1e-6, rtol=0)


def test_rot6d_round_trip():
    R = quat_to_matrix(random_quats(64))
    torch.testing.assert_close(rot6d_to_matrix(matrix_to_rot6d(R)), R)


def test_xyzw_to_wxyz():
    torch.testing.assert_close(xyzw_to_wxyz(torch.tensor([1.0, 2.0, 3.0, 4.0])), torch.tensor([4.0, 1.0, 2.0, 3.0]))
