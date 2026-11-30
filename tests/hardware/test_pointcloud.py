"""Analytic geometry independent of the implementation's ray-grid arithmetic."""
import numpy as np
import pytest

from hardware.sensors.lens import LensModel, MODE_FISHEYE_EQUIDISTANT
from hardware.sensors.pointcloud import depth_to_pointcloud, pointcloud_input, transform_points

TOLERANCE_M = 2e-6  # Declared before measuring: metre-scale geometry, float32 output.


def lens():
    return LensModel.from_focal_px(4, width=8, height=6)


def analytic_rays():
    u, v = np.meshgrid(np.arange(8) + .5, np.arange(6) + .5)
    rays = np.stack(((u - 4) / 4, (3 - v) / 4, -np.ones_like(u)), -1)
    return rays / np.linalg.norm(rays, axis=-1, keepdims=True)


def test_known_plane_ray_distance_is_not_axis_z():
    rays = analytic_rays()
    ranges = 2 / -rays[..., 2]
    points, valid = depth_to_pointcloud(ranges, lens())
    assert valid.all()
    np.testing.assert_allclose(points[..., 2], -2, atol=TOLERANCE_M)
    np.testing.assert_allclose(points, rays * ranges[..., None], atol=TOLERANCE_M)
    wrong, _ = depth_to_pointcloud(ranges, lens(), depth_kind="z")
    assert np.max(np.abs(wrong[..., 2] + 2)) > .2


def test_axis_z_is_explicit_and_produces_the_same_plane():
    ray_points, _ = depth_to_pointcloud(2 / -analytic_rays()[..., 2], lens())
    z_points, _ = depth_to_pointcloud(np.full((6, 8), 2), lens(), depth_kind="z")
    np.testing.assert_allclose(ray_points, z_points, atol=TOLERANCE_M)


def test_known_box_visible_face_and_occlusion():
    # A 1 m cube spans [-.5,.5] in X/Y and [-2,-1] in Z.
    rays = analytic_rays()
    distances = 1 / -rays[..., 2]
    hits = rays * distances[..., None]
    visible = (np.abs(hits[..., 0]) <= .5) & (np.abs(hits[..., 1]) <= .5)
    ranges = np.where(visible, distances, -1)
    points, valid = depth_to_pointcloud(ranges, lens())
    np.testing.assert_array_equal(valid, visible)
    np.testing.assert_allclose(points[valid, 2], -1, atol=TOLERANCE_M)
    assert np.all(np.abs(points[valid, :2]) <= .5)
    assert np.isnan(points[~valid]).all()  # No hidden back face or whole mesh.


def test_moving_camera_observes_stationary_world_plane():
    rays = analytic_rays()
    for position in ((0, 0, 0), (.3, -.2, .4)):
        ranges = (2 + position[2]) / -rays[..., 2]
        pose = np.array((*position, 0, 0, 0, 1))
        points, valid = depth_to_pointcloud(ranges, lens(), camera_to_world=pose)
        np.testing.assert_allclose(points[valid, 2], -2, atol=TOLERANCE_M)
        np.testing.assert_allclose(points, rays * ranges[..., None] + position, atol=TOLERANCE_M)


def test_camera_pose_rotates_as_xyzw():
    points = np.array([[[0., 0., -2.]]])
    pose = np.array([1, 2, 3, 0, np.sqrt(.5), 0, np.sqrt(.5)])
    np.testing.assert_allclose(transform_points(points, pose), [[[-1, 2, 3]]], atol=TOLERANCE_M)


def test_invalid_depth_is_masked_and_model_receives_a_mask():
    depth = np.ones((6, 8))
    depth[0, :5] = [0, -1, np.nan, np.inf, 11]
    points, valid = depth_to_pointcloud(depth, lens(), max_range=10)
    assert not valid[0, :5].any()
    assert np.isnan(points[0, :5]).all()
    model = pointcloud_input(points, valid)
    assert np.isfinite(model).all()
    np.testing.assert_array_equal(model[0, :5], np.zeros((5, 4)))
    np.testing.assert_array_equal(model[..., 3], valid)


def test_fisheye_uses_angular_projection():
    fish = LensModel.from_focal_px(4, width=8, height=6, mode=MODE_FISHEYE_EQUIDISTANT)
    points, valid = depth_to_pointcloud(np.full((6, 8), 2), fish)
    radius_px = np.hypot(.5 - 4, 3 - .5)
    np.testing.assert_allclose(points[0, 0, 2], -2 * np.cos(radius_px / 4), atol=TOLERANCE_M)
    np.testing.assert_allclose(np.linalg.norm(points[valid], axis=-1), 2, atol=TOLERANCE_M)


@pytest.mark.parametrize("bad", ["unknown", "distance_to_plane"])
def test_unknown_depth_convention_fails(bad):
    with pytest.raises(ValueError, match="convention"):
        depth_to_pointcloud(np.ones((6, 8)), lens(), depth_kind=bad)


def test_shape_and_bad_pose_are_refused():
    with pytest.raises(ValueError, match="shape"):
        depth_to_pointcloud(np.ones((8, 6)), lens())
    with pytest.raises(ValueError, match="unit"):
        depth_to_pointcloud(np.ones((6, 8)), lens(), camera_to_world=np.zeros(7))
