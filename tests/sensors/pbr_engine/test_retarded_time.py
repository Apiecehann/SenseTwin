"""Shared retarded-time geometry against an independent scalar oracle."""
from __future__ import annotations

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR
from sensetwin.sensors.audio.pbr_engine.physics import retarded_time
from sensetwin.sensors.audio.pbr_engine.physics.retarded_time import (
    RetardedTimeError, solve_retarded_geometry,
)
from retarded_reference import bisection_distance, clamped_position


def _linear_track(initial, speed, count, sample_rate=48_000.0):
    times = np.arange(count) / sample_rate
    positions = np.zeros((count, 3))
    positions[:, 0] = initial + speed * times
    return times, positions


def _solve(source, receiver, sample_rate=48_000.0, **options):
    times = np.arange(len(receiver)) / sample_rate
    return solve_retarded_geometry(
        lambda values: clamped_position(source, values, sample_rate),
        lambda values: clamped_position(receiver, values, sample_rate),
        times, sample_rate, source, receiver, **options)


def _counted_tracks(source, receiver, sample_rate):
    calls = {"source": 0, "receiver": 0}

    def source_at(values):
        calls["source"] += 1
        return clamped_position(source, values, sample_rate)

    def receiver_at(values):
        calls["receiver"] += 1
        return clamped_position(receiver, values, sample_rate)

    return source_at, receiver_at, calls


def test_converged_fixed_point_skips_redundant_geometry_validation(monkeypatch):
    times = np.arange(8) / 48_000.0
    source = np.zeros((8, 3))
    receiver = np.tile([1.0, 0.0, 0.0], (8, 1))
    source_at, receiver_at, calls = _counted_tracks(source, receiver, 48_000.0)
    validations = []
    monkeypatch.setattr(
        retarded_time, "_check_residual",
        lambda *args: validations.append(args))

    distance, retarded = solve_retarded_geometry(
        source_at, receiver_at, times, 48_000.0, source, receiver)

    assert calls == {"source": 1, "receiver": 1}
    assert validations == []
    np.testing.assert_array_equal(distance, np.ones(8))
    np.testing.assert_array_equal(retarded, times - 1.0 / C_AIR)


def test_fixed_point_fallback_retains_geometry_validation(monkeypatch):
    times, receiver = _linear_track(1.0, 0.5 * C_AIR, 16)
    source = np.zeros_like(receiver)
    source_at, receiver_at, calls = _counted_tracks(source, receiver, 48_000.0)
    fallbacks = []
    validations = []
    fallback = retarded_time._fallback
    check_residual = retarded_time._check_residual

    def counted_fallback(*args):
        fallbacks.append(args)
        return fallback(*args)

    def counted_check(*args):
        validations.append(args)
        return check_residual(*args)

    monkeypatch.setattr(retarded_time, "_FIXED_POINT_LIMIT", 0)
    monkeypatch.setattr(retarded_time, "_fallback", counted_fallback)
    monkeypatch.setattr(retarded_time, "_check_residual", counted_check)

    distance, retarded = solve_retarded_geometry(
        source_at, receiver_at, times, 48_000.0, source, receiver)

    assert len(fallbacks) == 1
    assert len(validations) == 1
    assert calls["source"] == calls["receiver"] > 2
    np.testing.assert_array_equal(validations[0][2], times)
    np.testing.assert_array_equal(validations[0][3], distance)
    np.testing.assert_array_equal(validations[0][4], retarded)
    assert np.all(np.isfinite(distance))
    assert np.all(np.isfinite(retarded))


def test_static_geometry_keeps_the_direct_distance_bitwise():
    source = np.array([[0.0, 0.0, 0.0]])
    receiver = np.array([[1.0, 2.0, 3.0]])
    distance, retarded = _solve(source, receiver)
    expected = np.linalg.norm(source - receiver, axis=-1)
    np.testing.assert_array_equal(distance, expected)
    np.testing.assert_array_equal(retarded, -expected / C_AIR)


def test_negative_emission_clamps_to_the_initial_receiver_pose():
    times, receiver = _linear_track(1.0, 20.0, 8)
    source = np.zeros((8, 3))
    distance, retarded = _solve(source, receiver)
    assert retarded[0] == pytest.approx(-1.0 / C_AIR)
    assert distance[0] == pytest.approx(1.0, rel=1.0e-13)
    assert distance[0] != pytest.approx(1.0 - 20.0 / C_AIR)


def test_moving_receiver_matches_independent_bisection():
    times, receiver = _linear_track(1.0, 20.0, 960)
    source = np.zeros_like(receiver)
    distance, retarded = _solve(source, receiver)
    source_at = lambda value: np.zeros(3)
    receiver_at = lambda value: clamped_position(receiver, value, 48_000.0)
    expected = np.array([
        bisection_distance(source_at, receiver_at, time, 20.0)
        for time in times
    ])
    np.testing.assert_allclose(distance, expected, rtol=2.0e-13, atol=1.0e-14)
    np.testing.assert_allclose(
        retarded, times - expected / C_AIR, rtol=0.0, atol=3.0e-15)


def test_long_track_roundoff_matches_oracle_and_is_deterministic():
    sample_rate = 1000.0
    times, receiver = _linear_track(0.23, 20.0, 21_600, sample_rate)
    receiver[:, 1:] = (-0.17, 0.94)
    source = np.zeros_like(receiver)
    first = _solve(source, receiver, sample_rate)
    second = _solve(source, receiver, sample_rate)
    for left, right in zip(first, second):
        np.testing.assert_array_equal(left, right)
    distance, retarded = first
    source_at = lambda value: np.zeros(3)
    receiver_at = lambda value: clamped_position(
        receiver, value, sample_rate)
    indices = np.array([0, 1, 140, 141, 142, 143, 144, 1_000,
                        10_799, 21_598, 21_599])
    expected = np.array([
        bisection_distance(source_at, receiver_at, times[index], 20.0)
        for index in indices
    ])
    np.testing.assert_allclose(
        distance[indices], expected, rtol=2.0e-13, atol=1.0e-14)
    time_roundoff = float(4.0 * np.finfo(float).eps * np.max(
        np.abs(times[indices])))
    np.testing.assert_allclose(
        retarded[indices], times[indices] - expected / C_AIR,
        rtol=0.0, atol=time_roundoff)


def test_moving_source_and_receiver_share_the_same_root():
    _, source = _linear_track(0.0, -12.0, 128)
    _, receiver = _linear_track(4.0, 20.0, 128)
    distance, retarded = _solve(source, receiver)
    times = np.arange(128) / 48_000.0
    source_at = lambda value: clamped_position(source, value, 48_000.0)
    receiver_at = lambda value: clamped_position(receiver, value, 48_000.0)
    expected = np.array([
        bisection_distance(source_at, receiver_at, time, 32.0)
        for time in times
    ])
    np.testing.assert_allclose(distance, expected, rtol=2.0e-13)
    assert np.all(np.isfinite(retarded))


def test_fixed_point_fallback_handles_half_the_speed_of_sound():
    _, receiver = _linear_track(1.0, 0.5 * C_AIR, 16)
    source = np.zeros_like(receiver)
    distance, _ = _solve(source, receiver)
    time = 15.0 / 48_000.0
    expected = bisection_distance(
        lambda value: np.zeros(3),
        lambda value: clamped_position(receiver, value, 48_000.0),
        time, 0.5 * C_AIR)
    assert distance[-1] == pytest.approx(expected, rel=2.0e-13)


def test_supersonic_motion_fails_explicitly():
    _, receiver = _linear_track(1.0, 1.1 * C_AIR, 8)
    with pytest.raises(RetardedTimeError, match="subsonic"):
        _solve(np.zeros_like(receiver), receiver)


def test_zero_distance_policies_remain_caller_owned():
    source = np.zeros((1, 3))
    receiver = np.zeros((1, 3))
    with pytest.raises(ValueError, match="nonzero"):
        _solve(source, receiver, reject_zero=True)
    distance, _ = _solve(source, receiver, minimum_distance=1.0e-6)
    np.testing.assert_array_equal(distance, [1.0e-6])


def test_non_finite_geometry_is_rejected():
    source = np.zeros((2, 3))
    receiver = np.array([[1.0, 0.0, 0.0], [np.nan, 0.0, 0.0]])
    with pytest.raises(ValueError, match="finite"):
        _solve(source, receiver)


def test_repeated_solve_is_bitwise_deterministic():
    _, receiver = _linear_track(2.0, 30.0, 64)
    source = np.zeros_like(receiver)
    first = _solve(source, receiver)
    second = _solve(source, receiver)
    for left, right in zip(first, second):
        np.testing.assert_array_equal(left, right)
