"""Read acquisition metadata from the frame already taken by the recorder."""
import numpy as np
from sensetwin.sensors.vision.camera_sample import _numpy


def recorded_camera_metadata(sensor, decision_time):
    # Accessing sensor.data can acquire a new frame. The recorder has already
    # acquired this decision's JPEG, so use its owned data and frame clock.
    data = sensor._data
    frame = _numpy(sensor.frame).reshape(-1)
    last = _numpy(sensor._timestamp_last_update).reshape(-1).astype(float)
    now = _numpy(sensor._timestamp).reshape(-1).astype(float)
    if np.any(frame <= 0) or np.any(now-last < -1e-5):
        raise ValueError('camera has no valid recorded acquisition')
    pose = np.concatenate((_numpy(data.pos_w), _numpy(data.quat_w_opengl)), axis=-1)
    acquired = decision_time-np.maximum(now-last, 0)
    cache = getattr(sensor, '_daily_recorded_metadata', None)
    if cache is not None:
        old_frame, old_last, old_pose, old_acquired = cache
        reused = (frame == old_frame) & (last == old_last)
        pose[reused] = old_pose[reused]
        acquired[reused] = old_acquired[reused]
    if not np.isfinite(pose).all() or np.any(acquired > decision_time+1e-5):
        raise ValueError('invalid recorded camera pose or clock')
    sensor._daily_recorded_metadata = (frame, last, pose.copy(), acquired.copy())
    timing = np.column_stack((acquired, acquired, np.full_like(acquired, decision_time),
                             np.ones_like(acquired)))
    return timing, pose
