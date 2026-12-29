"""Tests for mimic/shapes.py: exact primitive conversion, box merging, and Shape context."""

import numpy as np
import pytest
import torch
import mujoco

from rl_lab import superquadrics as sqm
from rl_lab.mimic.shapes import body_tokens, exact_shape_context, _merge_boxes, ShapeContext


def _make_model(xml: str) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(xml)


# ---------------------------------------------------------------- body_tokens


def test_single_box_body_gives_one_token():
    model = _make_model("""
    <mujoco><worldbody>
      <body name="obj" pos="0 0 0.5">
        <geom type="box" size="0.02 0.03 0.04"/>
      </body>
    </worldbody></mujoco>""")
    tokens = body_tokens(model, model.body("obj").id)
    assert tokens.shape == (1, sqm.TOKEN_DIM)
    # The scale should match the half-sizes
    torch.testing.assert_close(tokens[0, sqm.SCALE], torch.tensor([0.02, 0.03, 0.04]))


def test_cylinder_body_gives_one_token():
    model = _make_model("""
    <mujoco><worldbody>
      <body name="obj" pos="0 0 0.5">
        <geom type="cylinder" size="0.01 0.05"/>
      </body>
    </worldbody></mujoco>""")
    tokens = body_tokens(model, model.body("obj").id)
    assert tokens.shape == (1, sqm.TOKEN_DIM)


def test_capsule_body_gives_three_tokens():
    model = _make_model("""
    <mujoco><worldbody>
      <body name="obj" pos="0 0 0.5">
        <geom type="capsule" size="0.01 0.05"/>
      </body>
    </worldbody></mujoco>""")
    tokens = body_tokens(model, model.body("obj").id)
    assert tokens.shape == (3, sqm.TOKEN_DIM)
    # All points inside the capsule should be inside the token union
    assert sqm.inside(torch.tensor([0.0, 0.0, 0.055]), tokens)
    assert not sqm.inside(torch.tensor([0.0, 0.0, 0.065]), tokens)


# ---------------------------------------------------------------- box merging


def test_two_adjacent_boxes_merge_into_one():
    halfs = [np.array([0.01, 0.02, 0.03]), np.array([0.01, 0.02, 0.03])]
    positions = [np.array([0.0, 0.0, 0.0]), np.array([0.02, 0.0, 0.0])]
    h, p = _merge_boxes(halfs, positions)
    assert len(h) == 1
    np.testing.assert_allclose(h[0], [0.02, 0.02, 0.03], atol=1e-6)
    np.testing.assert_allclose(p[0], [0.01, 0.0, 0.0], atol=1e-6)


def test_non_adjacent_boxes_stay_separate():
    halfs = [np.array([0.01, 0.02, 0.03]), np.array([0.01, 0.02, 0.03])]
    positions = [np.array([0.0, 0.0, 0.0]), np.array([0.05, 0.0, 0.0])]
    h, p = _merge_boxes(halfs, positions)
    assert len(h) == 2


def test_three_boxes_in_a_row_merge():
    halfs = [np.array([0.01, 0.01, 0.01])] * 3
    positions = [np.array([0.0, 0.0, 0.0]), np.array([0.02, 0.0, 0.0]), np.array([0.04, 0.0, 0.0])]
    h, p = _merge_boxes(halfs, positions)
    assert len(h) == 1
    np.testing.assert_allclose(h[0], [0.03, 0.01, 0.01], atol=1e-6)
    np.testing.assert_allclose(p[0], [0.02, 0.0, 0.0], atol=1e-6)


def test_body_with_two_adjacent_boxes_merges_in_model():
    model = _make_model("""
    <mujoco><worldbody>
      <body name="obj" pos="0 0 0.5">
        <geom type="box" size="0.01 0.02 0.03" pos="0 0 0"/>
        <geom type="box" size="0.01 0.02 0.03" pos="0.02 0 0"/>
      </body>
    </worldbody></mujoco>""")
    tokens = body_tokens(model, model.body("obj").id)
    assert tokens.shape == (1, sqm.TOKEN_DIM)
    torch.testing.assert_close(tokens[0, sqm.SCALE], torch.tensor([0.02, 0.02, 0.03]))


def test_rotated_box_is_not_merged():
    """A rotated box should not be merged with an axis-aligned one."""
    model = _make_model("""
    <mujoco><worldbody>
      <body name="obj" pos="0 0 0.5">
        <geom type="box" size="0.01 0.02 0.03" pos="0 0 0"/>
        <geom type="box" size="0.01 0.02 0.03" pos="0.02 0 0" quat="0.707 0 0 0.707"/>
      </body>
    </worldbody></mujoco>""")
    tokens = body_tokens(model, model.body("obj").id)
    assert tokens.shape == (2, sqm.TOKEN_DIM)


# ---------------------------------------------------------------- exact_shape_context


def test_exact_shape_context_centres_on_volume_centroid():
    model = _make_model("""
    <mujoco><worldbody>
      <body name="obj" pos="0 0 0.5">
        <geom type="box" size="0.025 0.025 0.025"/>
      </body>
    </worldbody></mujoco>""")
    ctx = exact_shape_context(model, model.body("obj").id)
    assert isinstance(ctx, ShapeContext)
    # Token translation should be near zero (centred)
    np.testing.assert_allclose(ctx.tokens[0, sqm.TRANSLATION], [0, 0, 0], atol=2e-3)
    # frame_origin should be at the geom centre (which is at body origin)
    np.testing.assert_allclose(ctx.frame_origin, [0, 0, 0], atol=2e-3)


def test_exact_shape_context_of_offset_box():
    model = _make_model("""
    <mujoco><worldbody>
      <body name="obj" pos="0 0 0.5">
        <geom type="box" size="0.02 0.02 0.02" pos="0.1 0.2 0.3"/>
      </body>
    </worldbody></mujoco>""")
    ctx = exact_shape_context(model, model.body("obj").id)
    # frame_origin should be at the box centre in body coords
    np.testing.assert_allclose(ctx.frame_origin, [0.1, 0.2, 0.3], atol=2e-3)
    # token translation in Object frame should be zero
    np.testing.assert_allclose(ctx.tokens[0, sqm.TRANSLATION], [0, 0, 0], atol=2e-3)


# ---------------------------------------------------------------- shapes in ReferenceSet serialization


_has_mjw = False
try:
    import mujoco_warp  # noqa: F401
    _has_mjw = True
except ImportError:
    pass


@pytest.mark.skipif(not _has_mjw, reason="mujoco_warp not installed")
def test_shapes_round_trip_through_hdf5(tmp_path):
    from rl_lab.mimic.references import save_references, load_references, ReferenceSet, SceneInfo, Reference
    from rl_lab.mimic.scene import RobotReference
    tokens = np.random.randn(2, sqm.TOKEN_DIM).astype(np.float32)
    origin = np.array([0.1, 0.2, 0.3], dtype=np.float64)
    shapes = {"cubeA": tokens}
    shape_origins = {"cubeA": origin}
    info = SceneInfo(movable=["cubeA"], fixture=[], parked=[])
    ref = Reference("demo_0", RobotReference(np.zeros((10, 7)), np.zeros(10)), {"cubeA": np.zeros((10, 7))})
    rs = ReferenceSet("stack", info, [ref], [], shapes, shape_origins)
    path = tmp_path / "refs.hdf5"
    save_references(rs, path)
    loaded = load_references(path)
    assert loaded.shapes is not None
    np.testing.assert_array_equal(loaded.shapes["cubeA"], tokens)
    assert loaded.shape_origins is not None
    np.testing.assert_array_equal(loaded.shape_origins["cubeA"], origin)


# ---------------------------------------------------------------- SuperDec agreement


_has_superdec = False
try:
    from rl_lab.superquadrics import SUPERDEC_CKPT
    _has_superdec = SUPERDEC_CKPT.exists() and torch.cuda.is_available()
except Exception:
    pass


@pytest.mark.skipif(not _has_superdec, reason="SuperDec checkpoint or CUDA not available")
def test_superdec_agrees_with_exact_on_box():
    """SuperDec Shape context surface distance agrees with exact within tolerance (AC 1)."""
    from rl_lab.mimic.shapes import superdec_shape_context
    model = _make_model("""
    <mujoco><worldbody>
      <body name="obj" pos="0 0 0.5">
        <geom type="box" size="0.025 0.025 0.025"/>
      </body>
    </worldbody></mujoco>""")
    bid = model.body("obj").id
    exact = exact_shape_context(model, bid)
    superdec_model = sqm.load_superdec("cuda")
    sd = superdec_shape_context(model, bid, superdec_model, "cuda")
    # Sample points on the exact shape surface and check SuperDec distance
    exact_tokens = torch.as_tensor(exact.tokens, dtype=torch.float32)
    sd_tokens = torch.as_tensor(sd.tokens, dtype=torch.float32)
    g = torch.Generator().manual_seed(0)
    test_pts = 0.04 * torch.randn(256, 3, generator=g)
    exact_d = sqm.surface_distance(test_pts, exact_tokens)
    sd_d = sqm.surface_distance(test_pts, sd_tokens)
    # Tolerance: within 5 mm for a 2.5 cm half-size cube
    assert (exact_d - sd_d).abs().max() < 0.005, f"max surface distance mismatch: {(exact_d - sd_d).abs().max():.4f} m"
