"""Recorder metadata must not acquire a second image or relabel old frames."""
from types import SimpleNamespace
import numpy as np
from hardware.sensors.camera_metadata import recorded_camera_metadata


def test_read_metadata_does_not_touch_live_data():
    class Camera:
        @property
        def data(self):raise AssertionError('a second image acquisition was requested')
    camera=Camera()
    camera.frame=np.array([1]);camera._timestamp=np.array([1.])
    camera._timestamp_last_update=np.array([1.])
    camera._data=SimpleNamespace(pos_w=np.zeros((1,3)),quat_w_opengl=np.array([[0,0,0,1.]]))
    timing,pose=recorded_camera_metadata(camera,2.)
    np.testing.assert_allclose(timing,[[2,2,2,1]])
    camera._timestamp[:]=1.1;camera._data.pos_w[:]=4
    timing,pose=recorded_camera_metadata(camera,2.1)
    np.testing.assert_allclose(timing,[[2,2,2.1,1]])
    np.testing.assert_allclose(pose[:,:3],0)
    camera.frame+=1;camera._timestamp_last_update[:]=1.1
    timing,pose=recorded_camera_metadata(camera,2.1)
    np.testing.assert_allclose(timing,[[2.1,2.1,2.1,1]])
    np.testing.assert_allclose(pose[:,:3],4)
