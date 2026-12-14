"""Compact retarded-geometry broadcasts remain bitwise exact."""
from __future__ import annotations

import numpy as np
import pytest

from retarded_reference import clamped_position
from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR
from sensetwin.sensors.audio.pbr_engine.physics import (
    radiation_track,
    retarded_time,
)


def _broadcast_geometry(points, receivers, sample_rate, compact):
    times = np.arange(len(receivers)) / sample_rate
    source_now = points[:, None, :]
    receiver_now = receivers[None, :, :]
    if not compact:
        shape = (len(points), len(receivers), 3)
        source_now = np.broadcast_to(source_now, shape)
        receiver_now = np.broadcast_to(receiver_now, shape)

    def source_at(values):
        return np.broadcast_to(points[:, None, :], values.shape + (3,))

    def receiver_at(values):
        return clamped_position(receivers, values, sample_rate)

    return retarded_time.solve_retarded_geometry(
        source_at, receiver_at, times, sample_rate,
        source_now, receiver_now, reject_zero=True)


@pytest.mark.parametrize("speed", [0.0, 40.0, 0.5 * C_AIR])
def test_compact_broadcast_geometry_is_bitwise_exact(speed):
    sample_rate = 48_000.0
    points = np.array([
        [0.0, 0.0, 0.0],
        [0.01, 0.02, -0.01],
        [-0.02, 0.01, 0.03],
    ])
    receivers = np.tile([1.0, -0.17, 0.94], (64, 1))
    receivers[:, 0] += speed * np.arange(len(receivers)) / sample_rate
    expected = _broadcast_geometry(points, receivers, sample_rate, False)
    actual = _broadcast_geometry(points, receivers, sample_rate, True)
    assert actual[0].shape == (len(points), len(receivers))
    for left, right in zip(actual, expected):
        np.testing.assert_array_equal(left, right)


def test_compact_broadcast_fallback_is_bitwise_exact(monkeypatch):
    monkeypatch.setattr(retarded_time, "_FIXED_POINT_LIMIT", 0)
    sample_rate = 48_000.0
    points = np.array([
        [0.0, 0.0, 0.0],
        [0.01, 0.02, -0.01],
        [-0.02, 0.01, 0.03],
    ])
    receivers = np.tile([1.0, -0.17, 0.94], (16, 1))
    receivers[:, 0] += 0.5 * C_AIR * np.arange(len(receivers)) / sample_rate
    expected = _broadcast_geometry(points, receivers, sample_rate, False)
    actual = _broadcast_geometry(points, receivers, sample_rate, True)
    for left, right in zip(actual, expected):
        np.testing.assert_array_equal(left, right)


def test_retarded_distance_passes_compact_position_tracks(monkeypatch):
    points = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])
    receivers = np.tile([1.0, 0.2, 0.5], (5, 1))
    times = np.arange(len(receivers)) / 1000.0
    seen = {}

    def solve(source_at, receiver_at, values, sample_rate,
              source_now, receiver_now, *, minimum_distance, reject_zero,
              geometry_at):
        assert minimum_distance == 0.0
        assert reject_zero
        assert geometry_at is None
        seen["source"] = source_now
        seen["receiver"] = receiver_now
        shape = (len(points), len(values))
        return np.zeros(shape), np.zeros(shape)

    monkeypatch.setattr(retarded_time, "solve_retarded_geometry", solve)
    actual = radiation_track._retarded_distance(
        points, receivers, times, lambda values: receivers[0], 1000.0)
    assert seen["source"].shape == (len(points), 1, 3)
    assert seen["receiver"].shape == (1, len(receivers), 3)
    assert np.shares_memory(seen["source"], points)
    assert np.shares_memory(seen["receiver"], receivers)
    np.testing.assert_array_equal(actual, np.zeros((len(points), len(times))))


@pytest.mark.parametrize("compact", [False, True])
def test_broadcast_zero_distance_check_remains_exact(compact):
    points = np.zeros((2, 3))
    receivers = np.zeros((4, 3))
    with pytest.raises(ValueError, match="nonzero"):
        _broadcast_geometry(points, receivers, 1000.0, compact)


@pytest.mark.parametrize("compact", [False, True])
def test_broadcast_nonfinite_check_remains_exact(compact):
    points = np.zeros((2, 3))
    receivers = np.tile([1.0, 0.0, 0.0], (4, 1))
    receivers[2, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        _broadcast_geometry(points, receivers, 1000.0, compact)


@pytest.mark.parametrize("compact", [False, True])
def test_broadcast_receiver_speed_does_not_enter_source_bound(compact):
    points = np.zeros((2, 3))
    receivers = np.tile([1.0, 0.0, 0.0], (4, 1))
    receivers[:, 0] += 1.1 * C_AIR * np.arange(len(receivers)) / 1000.0
    distance, retarded = _broadcast_geometry(
        points, receivers, 1000.0, compact)
    expected = receivers[None, :, 0]
    np.testing.assert_allclose(
        distance, np.broadcast_to(expected, distance.shape))
    assert np.all(np.isfinite(retarded))
