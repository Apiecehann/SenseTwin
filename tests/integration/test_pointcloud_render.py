"""Metre-scale geometry measured from Newton's real ray-distance output."""
import numpy as np
import pytest
import warp as wp
import newton
from newton.sensors import SensorTiledCamera

from hardware.sensors.lens import LensModel
from hardware.sensors.rays import camera_rays
from hardware.sensors.pointcloud import depth_to_pointcloud

pytestmark = pytest.mark.slow
TOLERANCE_M = .002  # Fixed before executing: 2 mm for 64x48 pixel geometry.
WIDTH, HEIGHT = 64, 48


@pytest.fixture(scope="module")
def geometry():
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    body = builder.add_body(xform=wp.transform((0., 0., .25), wp.quat_identity()))
    builder.add_shape_box(body, hx=.25, hy=.25, hz=.25)
    model = builder.finalize(device="cuda:0")
    state = model.state()
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    model.bvh_refit_shapes(state)
    sensor = SensorTiledCamera(model)
    lens = LensModel.from_focal_px(48, width=WIDTH, height=HEIGHT)
    depth = sensor.utils.create_depth_image_output(WIDTH, HEIGHT)
    rays = camera_rays(lens, device="cuda:0")

    def read(position):
        pose = np.array([*position, 0, 0, 0, 1], np.float32)
        transforms = wp.array(pose.reshape(1, 1, 7), dtype=wp.transformf, device="cuda:0")
        sensor.update(state, transforms, rays, depth_image=depth)
        points, valid = depth_to_pointcloud(depth.numpy()[0, 0], lens, camera_to_world=pose)
        return points, valid
    return read


def test_rendered_plane_has_known_height(geometry):
    points, valid = geometry((0., 0., 2.))
    outside = valid & ((np.abs(points[..., 0]) > .3) | (np.abs(points[..., 1]) > .3))
    error = np.max(np.abs(points[..., 2][outside]))
    print(f"plane_max_error_m={error:.9g}")
    assert outside.sum() > 100
    assert error < TOLERANCE_M


def test_rendered_box_has_known_top_and_occludes_ground(geometry):
    points, valid = geometry((0., 0., 2.))
    inside = valid & (np.abs(points[..., 0]) < .20) & (np.abs(points[..., 1]) < .20)
    error = np.max(np.abs(points[..., 2][inside] - .5))
    print(f"box_top_max_error_m={error:.9g},visible_pixels={inside.sum()}")
    assert inside.sum() > 25
    assert error < TOLERANCE_M


def test_moving_rendered_camera_preserves_world_surfaces(geometry):
    errors = []
    for position in ((.15, -.1, 2.), (-.15, .1, 2.3)):
        points, valid = geometry(position)
        outside = valid & ((np.abs(points[..., 0]) > .3) | (np.abs(points[..., 1]) > .3))
        errors.append(float(np.max(np.abs(points[..., 2][outside]))))
    print(f"moving_camera_max_world_errors_m={errors}")
    assert max(errors) < TOLERANCE_M
