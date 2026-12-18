"""CPU and CUDA equivalence checks for fused ShapesSight casting."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from sensetwin.sensors.tactile.pad import PadGrid
from sensetwin.sensors.tactile.vbts_scene import ShapesSight
from sensetwin.sensors.tactile.vbts_shapes import pad_rays_to_world_kernel


def test_pad_ray_transform_cpu_matches_numpy() -> None:
    origins = np.array([[0.01, 0.0, 0.01], [0.0, 0.02, 0.01]], np.float32)
    directions = np.array([[0.0, 0.0, -1.0], [0.1, 0.0, -1.0]], np.float32)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    angle = 0.37
    rotation = np.array([
        [np.cos(angle), -np.sin(angle), 0.0],
        [np.sin(angle), np.cos(angle), 0.0],
        [0.0, 0.0, 1.0],
    ], np.float32)
    translation = np.array([0.2, -0.1, 0.03], np.float32)
    out_o = wp.zeros(2, dtype=wp.vec3, device="cpu")
    out_d = wp.zeros(2, dtype=wp.vec3, device="cpu")
    wp.launch(
        pad_rays_to_world_kernel, dim=2, device="cpu",
        inputs=[
            wp.array(origins, dtype=wp.vec3, device="cpu"),
            wp.array(directions, dtype=wp.vec3, device="cpu"),
            wp.array(rotation[None], dtype=wp.mat33, device="cpu"),
            wp.array(translation[None], dtype=wp.vec3, device="cpu"),
            0.006, 0.01,
        ],
        outputs=[out_o, out_d],
    )
    shift = (0.006 - 0.01) / directions[:, 2]
    expected_o = (origins + shift[:, None] * directions) @ rotation.T
    expected_o += translation
    expected_d = directions @ rotation.T
    np.testing.assert_allclose(out_o.numpy(), expected_o, atol=1e-7)
    np.testing.assert_allclose(out_d.numpy(), expected_d, atol=1e-7)


def _legacy_heights(model, grid, frame, thickness, world):
    from newton import intersect_ray

    origins, directions = grid.rays()
    rotation, translation = frame[:3, :3], frame[:3, 3]
    start = thickness - grid.pixel_size
    shift = (start - grid.ray_start_level) / directions[:, 2]
    world_o = origins + shift[:, None] * directions
    world_o = world_o @ rotation.T + translation
    world_d = directions @ rotation.T
    distance = wp.zeros(grid.n_pixels, dtype=wp.float32, device="cuda:0")
    intersect_ray(
        model,
        ray_origins=wp.array(world_o, dtype=wp.vec3, device="cuda:0"),
        ray_directions=wp.array(world_d, dtype=wp.vec3, device="cuda:0"),
        ray_worlds=wp.full(
            grid.n_pixels, world, dtype=wp.int32, device="cuda:0",
        ),
        out_dist=distance,
    )
    travelled = distance.numpy()
    height = start + travelled * directions[:, 2]
    height[travelled < 0.0] = -1.0
    clipped = np.clip(height, 0.0, grid.depth_clip)
    return clipped.reshape(grid.height, grid.width)


@pytest.mark.skipif(
    not wp.get_device("cuda:0").is_cuda, reason="CUDA BVH required",
)
def test_fused_cuda_matches_two_launch_reference() -> None:
    import newton

    builder = newton.ModelBuilder()
    for world in range(2):
        sub = newton.ModelBuilder()
        x = world * 0.05
        body = sub.add_body(xform=wp.transform(
            wp.vec3(x, 0.0, -0.021), wp.quat_identity(),
        ))
        sub.add_shape_box(body, hx=0.02, hy=0.02, hz=0.005)
        builder.add_world(sub)
    model = builder.finalize(device="cuda:0")
    state = model.state()
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    sight = ShapesSight(model, lambda: state, device="cuda:0")
    grid = PadGrid(width=5, height=4, pixel_size=0.001)
    frame = np.eye(4, dtype=np.float32)
    for world in (0, 1, -1):
        actual = sight.heights(frame, grid, 0.006, world=world)
        expected = _legacy_heights(model, grid, frame, 0.006, world)
        np.testing.assert_allclose(actual, expected, atol=1e-7)
    frame[:3, :3] = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    frame[:3, 3] = [0.03, -0.02, 0.01]
    np.testing.assert_allclose(
        sight.heights(frame, grid, 0.006, world=1),
        _legacy_heights(model, grid, frame, 0.006, 1), atol=1e-7,
    )


def test_missing_shape_bvh_is_a_hard_failure() -> None:
    sight = object.__new__(ShapesSight)
    sight.model = SimpleNamespace(bvh_shapes=None)
    with pytest.raises(RuntimeError, match="no shape BVH"):
        sight.heights(np.eye(4), PadGrid(width=2, height=2), 0.006)


def test_fused_launch_failure_propagates(monkeypatch) -> None:
    failure = RuntimeError("CUDA launch failed")

    def fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr(wp, "launch", fail)
    sight = object.__new__(ShapesSight)
    sight._count = 4
    sight.device = "cpu"
    sight._shape_exclude = None
    sight._origins_local = None
    sight._directions_local = None
    sight._rotation = None
    sight._translation = None
    sight._worlds = None
    sight._start_level = 0.005
    sight._height = None
    sight.model = SimpleNamespace(
        bvh_shapes=SimpleNamespace(id=0),
        bvh_shapes_group_roots=None, bvh_shape_enabled=None,
        bvh_shape_world_transforms=None, shape_type=None,
        shape_scale=None, shape_source_ptr=None,
    )
    with pytest.raises(RuntimeError) as caught:
        sight._launch_fused(PadGrid(width=2, height=2))
    assert caught.value is failure
