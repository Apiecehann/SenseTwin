"""Paired retarded distance and cached hold metadata regressions."""

from __future__ import annotations

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.posed_geometry import (
    _TrackGeometry, _rotate,
)
from sensetwin.sensors.audio.pbr_engine.physics.posed_track import (
    pose_at, pose_track,
)


def _geometry(count=8):
    positions = np.linspace(0.0, 0.01, count)
    poses = np.zeros((count, 7))
    poses[:, 0] = positions
    poses[:, 6] = 1.0
    track = pose_track(poses)
    times = np.arange(count) / 48_000.0
    world = np.tile([1.0, 0.0, 0.0], (count, 1))
    return _TrackGeometry(track, times, world, 48_000.0)


def _all_pairs_reference(geometry, points, emission, receive):
    values = np.asarray(emission)
    if not np.array_equal(receive, geometry.times):
        raise ValueError("receiver times must match current times")
    flat = values.reshape(-1, len(geometry.times))
    position, quaternion = pose_at(
        geometry.pose, flat.reshape(-1), geometry.sample_rate)
    world = np.broadcast_to(geometry.world, flat.shape + (3,))
    local = _rotate(
        world.reshape(-1, 1, 3) - position[:, None, :],
        quaternion[:, None, :], inverse=True)
    distance = np.linalg.norm(local - points[None, :, :], axis=-1)
    distance = distance.reshape((len(flat), len(geometry.times), len(points)))
    if values.ndim > 1:
        return np.einsum("ntn->nt", distance).reshape(values.shape)
    return np.moveaxis(distance[0], -1, 0)


@pytest.mark.parametrize("nodes", [1, 3, 8])
@pytest.mark.parametrize("vector_times", [False, True])
def test_paired_distance_matches_all_pairs_reference(nodes, vector_times):
    geometry = _geometry()
    points = np.arange(nodes * 3, dtype=float).reshape(nodes, 3) / 1000.0
    emission = geometry.times - 0.001
    if not vector_times:
        emission = np.broadcast_to(emission, (nodes, len(geometry.times)))
    expected = _all_pairs_reference(geometry, points, emission, geometry.times)
    actual = geometry.distance(points, emission, geometry.times)
    np.testing.assert_array_equal(actual, expected)
