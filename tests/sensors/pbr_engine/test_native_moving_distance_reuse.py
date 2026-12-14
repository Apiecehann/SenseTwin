"""Fixed-receiver reuse across constant posed-source segments."""
from __future__ import annotations

import numpy as np
import pytest

from test_native_moving_distance import native_batch
from sensetwin.sensors.audio.pbr_engine.physics import (
    radiation_geometry_warp,
)
from sensetwin.sensors.audio.pbr_engine.physics.posed_geometry import (
    _TrackGeometry,
)
from sensetwin.sensors.audio.pbr_engine.physics.posed_track import pose_track
from sensetwin.sensors.audio.pbr_engine.render.native_moving_distance import (
    moving_distance_job,
)


def _fixed_problem():
    first = np.array([0.01, -0.02, 0.03, 0.0, 0.0, 0.0, 1.0])
    second = np.array([-0.04, 0.01, 0.02, 0.0, 0.0, 0.0, -1.0])
    track = pose_track(np.vstack((np.tile(first, (5, 1)),
                                  np.tile(second, (5, 1)))))
    points = np.array([[0.0, 0.0, 0.0], [0.02, -0.01, 0.03]])
    receivers = np.broadcast_to([0.1, 0.2, 0.3], (20, 3))
    times = np.arange(20, dtype=float) / 1000.0
    geometry = _TrackGeometry(track, times, receivers, 1000.0)
    ratio, travel = geometry.bracket_bound
    current = np.linalg.norm(
        points[:, None, :] - receivers[None, :, :], axis=-1)
    arrays = (track, points, receivers, times, current,
              np.full(20, ratio), np.full(20, travel))
    return arrays, geometry


def test_fixed_receiver_reuses_only_constant_pose_segments(native_batch):
    arrays, geometry = _fixed_problem()
    job, distances, flags = moving_distance_job(
        *arrays, sample_rate=1000.0)
    np.testing.assert_array_equal(native_batch.run([job]), [0])
    np.testing.assert_array_equal(flags, 0)
    expected = radiation_geometry_warp.cpu_tracked_distance(
        arrays[1], arrays[2], arrays[3], lambda _values: arrays[2],
        1000.0, geometry)
    np.testing.assert_allclose(distances, expected, rtol=3e-13, atol=3e-14)
    np.testing.assert_array_equal(
        distances[:, 15:], np.broadcast_to(distances[:, 15:16], (2, 5)))


def test_reuse_keeps_per_sample_invalid_current_flags(native_batch):
    arrays, _geometry = _fixed_problem()
    arrays = list(arrays)
    arrays[4] = arrays[4].copy()
    arrays[4][0, 7] = np.nan
    job, distances, flags = moving_distance_job(
        *arrays, sample_rate=1000.0)
    np.testing.assert_array_equal(native_batch.run([job]), [0])
    assert flags[0, 7] == 1 and np.isnan(distances[0, 7])
    assert flags[0, 6] == 0 and np.isfinite(distances[0, 6])
    assert flags[0, 8] == 0 and np.isfinite(distances[0, 8])


def test_native_batch_validates_pose_without_python_duplication(native_batch):
    arrays, _geometry = _fixed_problem()
    arrays = list(arrays)
    arrays[0] = arrays[0].copy()
    arrays[0][0, 3:] *= 2.0
    with pytest.raises(ValueError, match="rejected input"):
        native_batch.moving_distance(
            *arrays, sample_rate=1000.0, minimum_distance=0.0)
