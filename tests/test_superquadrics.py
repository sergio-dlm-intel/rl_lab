import math

import torch

from rl_lab import superquadrics as sqm
from rl_lab.geometry import quat_to_matrix
from rl_lab.superquadrics import TOKEN_DIM


def box(half, t=(0.0, 0.0, 0.0), exist=1.0):
    tok = sqm.primitive("box", half, t=t)
    tok[sqm.EXIST] = exist
    return tok


def test_pack_unpack_round_trip():
    tokens = torch.randn(2, 16, TOKEN_DIM)
    torch.testing.assert_close(sqm.pack(sqm.unpack(tokens)), tokens)


def test_box_inside_outside():
    tokens = box((0.02, 0.03, 0.04))[None]
    points = torch.tensor([[0.0, 0.0, 0.0], [0.018, 0.0, 0.0], [0.0, 0.0, 0.036], [0.025, 0.0, 0.0], [0.0, 0.0, 0.05]])
    assert sqm.inside(points, tokens).tolist() == [True, True, True, False, False]


def test_cylinder_axis_is_local_z():
    tokens = sqm.primitive("cylinder", (0.01, 0.05))[None]
    points = torch.tensor([[0.009, 0.0, 0.045], [0.0, 0.009, -0.045], [0.0, 0.0, 0.055], [0.011, 0.0, 0.0]])
    assert sqm.inside(points, tokens).tolist() == [True, True, False, False]


def test_sphere_radial_distance_is_euclidean():
    tokens = sqm.primitive("sphere", (0.05,))[None]
    d = sqm.radial_distance(torch.tensor([0.12, 0.0, 0.0]), tokens)
    torch.testing.assert_close(d, torch.tensor([0.07]))


def test_ghost_slots_are_ignored():
    tokens = torch.stack([box((0.02,) * 3), box((0.5,) * 3, exist=0.1)])
    far = torch.tensor([0.3, 0.0, 0.0])
    assert sqm.real_mask(tokens).tolist() == [True, False]
    assert not sqm.inside(far, tokens)
    torch.testing.assert_close(sqm.surface_distance(far, tokens), sqm.radial_distance(far, tokens[:1])[0])
    assert math.isinf(sqm.surface_distance(far, tokens[1:]).item())


def test_transform_moves_the_shape_rigidly():
    g = torch.Generator().manual_seed(0)
    tokens = torch.stack([box((0.03, 0.01, 0.02), t=(0.02, 0.0, 0.0)), sqm.primitive("cylinder", (0.01, 0.04))])
    q = torch.nn.functional.normalize(torch.randn(4, generator=g), dim=0)
    R, t = quat_to_matrix(q), torch.tensor([0.4, -0.1, 0.2])
    points = 0.05 * torch.randn(512, 3, generator=g)
    moved = sqm.transform(tokens, R, t)
    assert sqm.inside(points, tokens).any() and not sqm.inside(points, tokens).all()
    assert torch.equal(sqm.inside(points @ R.T + t, moved), sqm.inside(points, tokens))
    torch.testing.assert_close(sqm.radial_distance(points @ R.T + t, moved), sqm.radial_distance(points, tokens))


def test_transform_is_batched():
    tokens = box((0.02,) * 3).expand(5, 3, TOKEN_DIM)
    t = torch.arange(15, dtype=torch.float32).view(5, 3)
    moved = sqm.transform(tokens, torch.eye(3).expand(5, 3, 3), t)
    torch.testing.assert_close(moved[..., sqm.TRANSLATION], t[:, None].expand(5, 3, 3))


def test_capsule_axis_is_local_z():
    tokens = sqm.primitive("capsule", (0.01, 0.05))  # (3, 18): trunk + 2 caps
    assert tokens.shape == (3, TOKEN_DIM)
    assert sqm.inside(torch.tensor([0.009, 0.0, 0.03]), tokens)
    assert sqm.inside(torch.tensor([0.0, 0.0, 0.055]), tokens)
    assert sqm.inside(torch.tensor([0.0, 0.0, -0.055]), tokens)
    assert not sqm.inside(torch.tensor([0.0, 0.0, 0.065]), tokens)
    assert not sqm.inside(torch.tensor([0.012, 0.0, 0.0]), tokens)


def test_volume_centroid_of_single_box_is_its_centre():
    tokens = box((0.02, 0.03, 0.04), t=(0.1, 0.2, 0.3))[None]
    centroid = sqm.volume_centroid(tokens)
    torch.testing.assert_close(centroid, torch.tensor([0.1, 0.2, 0.3]), atol=1e-3, rtol=0)


def test_volume_centroid_of_two_boxes_is_between_them():
    t1 = box((0.02,) * 3, t=(-0.05, 0.0, 0.0))
    t2 = box((0.02,) * 3, t=(0.05, 0.0, 0.0))
    tokens = torch.stack([t1, t2])
    centroid = sqm.volume_centroid(tokens)
    torch.testing.assert_close(centroid, torch.tensor([0.0, 0.0, 0.0]), atol=1e-3, rtol=0)


def test_volume_centroid_ignores_ghost_slots():
    t1 = box((0.02,) * 3, t=(0.0, 0.0, 0.0))
    t2 = box((0.5,) * 3, t=(10.0, 0.0, 0.0), exist=0.1)
    tokens = torch.stack([t1, t2])
    centroid = sqm.volume_centroid(tokens)
    torch.testing.assert_close(centroid, torch.tensor([0.0, 0.0, 0.0]), atol=1e-3, rtol=0)
