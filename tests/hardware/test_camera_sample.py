"""Frame age, ownership and reset checks against an independently controlled clock."""
from types import SimpleNamespace

import numpy as np
import pytest

from hardware.sensors import camera_sample as module
from hardware.sensors.lens import LensModel


def sensor():
    return SimpleNamespace(frame=np.array([1, 1]), _timestamp=np.array([1., 1.]),
        _timestamp_last_update=np.array([1., 1.]),
        data=SimpleNamespace(pos_w=np.zeros((2, 3)), quat_w_opengl=np.tile([0., 0., 0., 1.], (2, 1))))


@pytest.fixture
def fixture(monkeypatch):
    rgb = np.ones((2, 2, 2, 3), np.uint8)
    depth = np.ones((2, 2, 2), np.float32)
    monkeypatch.setattr(module, "frames_from_sensor", lambda _: (rgb, depth))
    return sensor(), LensModel.from_focal_px(2, width=2, height=2), rgb, depth


def test_slow_camera_keeps_original_time_pose_and_owned_values(fixture):
    cam, lens, rgb, depth = fixture
    first = module.sample_camera(cam, lens, 10.)
    cam._timestamp[:] = 1.05
    cam.data.pos_w[:] = 5  # A latest-pose read is not an old frame's pose.
    reused = module.sample_camera(cam, lens, 10.05)
    np.testing.assert_allclose(reused.timing[:, :2], 10.)
    np.testing.assert_allclose(reused.pose[:, :3], 0.)
    rgb[:] = 9
    depth[:] = 3
    cam.frame += 1
    cam._timestamp_last_update[:] = 1.1
    cam._timestamp[:] = 1.1
    updated = module.sample_camera(cam, lens, 10.1)
    np.testing.assert_allclose(updated.timing[:, :2], 10.1)
    np.testing.assert_allclose(updated.pose[:, :3], 5.)
    assert np.all(first.rgb == 1) and np.all(first.depth == 1)


def test_partial_reset_does_not_reuse_previous_episode(fixture):
    cam, lens, rgb, _ = fixture
    module.sample_camera(cam, lens, 10.)
    module.reset_camera_sample(cam, np.array([0]))
    rgb[0] = 4
    cam._timestamp[0] = cam._timestamp_last_update[0] = 0.
    sample = module.sample_camera(cam, lens, 11.)
    assert sample.rgb[0, 0, 0, 0] == 4
    np.testing.assert_allclose(sample.timing[:, 0], [11., 10.])


def test_absent_required_depth_fails(fixture, monkeypatch):
    cam, lens, rgb, _ = fixture
    monkeypatch.setattr(module, "frames_from_sensor", lambda _: (rgb, None))
    sample = module.sample_camera(cam, lens, 10.)
    with pytest.raises(ValueError, match="no depth"):
        sample.values("depth")


def test_future_acquisition_is_refused(fixture):
    cam, lens, _, _ = fixture
    cam._timestamp_last_update[:] = 2
    with pytest.raises(ValueError, match="later"):
        module.sample_camera(cam, lens, 10.)
