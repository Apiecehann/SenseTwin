"""Standard moving-receiver retarded geometry and analytic regressions."""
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
    calls = {"source": [], "receiver": []}

    def source_at(values):
        calls["source"].append(np.array(values, copy=True))
        return clamped_position(source, values, sample_rate)

    def receiver_at(values):
        calls["receiver"].append(np.array(values, copy=True))
        return clamped_position(receiver, values, sample_rate)

    return source_at, receiver_at, calls


def _oracle(source, receiver, times, sample_rate, speed):
    source_at = lambda value: clamped_position(source, value, sample_rate)
    receiver_at = lambda value: clamped_position(receiver, value, sample_rate)
    return np.array([
        bisection_distance(source_at, receiver_at, time, speed)
        for time in times
    ])


def test_static_geometry_keeps_the_direct_distance_bitwise():
    source = np.array([[0.0, 0.0, 0.0]])
    receiver = np.array([[1.0, 2.0, 3.0]])
    distance, retarded = _solve(source, receiver)
    expected = np.linalg.norm(source - receiver, axis=-1)
    np.testing.assert_array_equal(distance, expected)
    np.testing.assert_array_equal(retarded, -expected / C_AIR)


def test_static_paths_sample_receiver_once_and_skip_final_validation(
        monkeypatch):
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
    assert len(calls["source"]) == len(calls["receiver"]) == 1
    np.testing.assert_array_equal(calls["receiver"][0], times)
    assert validations == []
    np.testing.assert_array_equal(distance, np.ones(8))
    np.testing.assert_array_equal(retarded, times - 1.0 / C_AIR)


@pytest.mark.parametrize("force_fallback", [False, True])
def test_moving_receiver_analytic_roots_and_time_spies(monkeypatch,
                                                       force_fallback):
    sample_rate = 48_000.0
    times = np.array([0.0, 0.01])
    _, receiver = _linear_track(1.0, 20.0, 2, sample_rate)
    receiver[1, 0] = 1.2
    source = np.zeros_like(receiver)
    source_at, receiver_at, calls = _counted_tracks(
        source, receiver, sample_rate)
    if force_fallback:
        monkeypatch.setattr(retarded_time, "_FIXED_POINT_LIMIT", 0)
    distance, retarded = solve_retarded_geometry(
        source_at, receiver_at, times, sample_rate, source, receiver)
    expected = np.array([1.0, 1.2])
    np.testing.assert_allclose(distance, expected, rtol=0.0, atol=2.0e-15)
    np.testing.assert_allclose(
        retarded, times - expected / C_AIR, rtol=0.0, atol=3.0e-17)
    assert retarded[0] == pytest.approx(-1.0 / C_AIR, abs=1.0e-17)
    assert all(np.array_equal(value, times) for value in calls["receiver"])
    assert calls["source"]
    assert any(np.any(value < 0.0) for value in calls["source"])


def test_moving_source_static_receiver_matches_analytic_root_and_oracle():
    sample_rate = 48_000.0
    times, source = _linear_track(0.0, -12.0, 1920, sample_rate)
    receiver = np.tile([4.0, 0.0, 0.0], (1920, 1))
    distance, retarded = _solve(source, receiver, sample_rate)
    expected = np.where(
        times >= 4.0 / C_AIR, (4.0 + 12.0 * times) / (1.0 + 12.0 / C_AIR),
        4.0)
    np.testing.assert_allclose(distance, expected, rtol=2.0e-13, atol=1.0e-14)
    np.testing.assert_allclose(
        retarded, times - expected / C_AIR, rtol=0.0, atol=3.0e-15)
    oracle = _oracle(source, receiver, times, sample_rate, 12.0)
    np.testing.assert_allclose(distance, oracle, rtol=2.0e-13, atol=1.0e-14)


def test_opposite_motion_has_absolute_delay_and_amplitude_root():
    sample_rate = 48_000.0
    times, source = _linear_track(0.0, -20.0, 1920, sample_rate)
    _, receiver = _linear_track(4.0, 20.0, 1920, sample_rate)
    distance, retarded = _solve(source, receiver, sample_rate)
    current = 4.0 + 20.0 * times
    propagated = (4.0 + 40.0 * times) / (1.0 + 20.0 / C_AIR)
    expected = np.where(times >= 4.0 / (C_AIR - 20.0), propagated, current)
    np.testing.assert_allclose(distance, expected, rtol=2.0e-13, atol=1.0e-14)
    np.testing.assert_allclose(
        retarded, times - expected / C_AIR, rtol=0.0, atol=3.0e-15)
    assert distance[-1] < 4.0 + 40.0 * times[-1]
    assert distance[-1] > 4.0


def test_common_translation_uses_emission_time_separation():
    sample_rate = 48_000.0
    times, source = _linear_track(0.0, 20.0, 1280, sample_rate)
    _, receiver = _linear_track(4.0, 20.0, 1280, sample_rate)
    distance, retarded = _solve(source, receiver, sample_rate)
    delayed = 4.0 / (1.0 - 20.0 / C_AIR)
    expected = np.where(
        times >= delayed / C_AIR, delayed, 4.0 + 20.0 * times)
    np.testing.assert_allclose(distance, expected, rtol=0.0, atol=1.0e-14)
    np.testing.assert_allclose(
        retarded, times - expected / C_AIR, rtol=0.0, atol=5.0e-16)


def test_source_only_subsonic_bound_allows_fast_receiver():
    sample_rate = 48_000.0
    times, source = _linear_track(0.0, 0.75 * C_AIR, 32, sample_rate)
    _, receiver = _linear_track(4.0, -0.75 * C_AIR, 32, sample_rate)
    distance, _ = _solve(source, receiver, sample_rate)
    expected = _oracle(source, receiver, times, sample_rate, 0.75 * C_AIR)
    np.testing.assert_allclose(distance, expected, rtol=3.0e-13, atol=1.0e-14)


def test_supersonic_source_fails_but_supersonic_receiver_does_not():
    sample_rate = 48_000.0
    _, source = _linear_track(0.0, 1.1 * C_AIR, 8, sample_rate)
    receiver = np.tile([1.0, 0.0, 0.0], (8, 1))
    with pytest.raises(RetardedTimeError, match="subsonic"):
        _solve(source, receiver, sample_rate)
    source = np.zeros_like(receiver)
    _, receiver = _linear_track(1.0, 1.1 * C_AIR, 8, sample_rate)
    distance, _ = _solve(source, receiver, sample_rate)
    np.testing.assert_allclose(
        distance, 1.0 + 1.1 * C_AIR * np.arange(8) / sample_rate)


def test_held_track_speed_uses_hold_interval():
    hold = 1600
    source = np.zeros((3 * hold, 3))
    source[:, 0] = np.repeat([0.0, 0.02, 0.04], hold)
    receiver = np.tile([1.0, 0.0, 0.0], (len(source), 1))

    distance, retarded = _solve(source, receiver)

    assert np.isfinite(distance).all()
    assert np.isfinite(retarded).all()


def test_zoh_correction_keeps_continuous_interpolation_bracket(monkeypatch):
    monkeypatch.setattr(retarded_time, "_FIXED_POINT_LIMIT", 0)
    sample_rate = 48_000.0
    hold = 960
    source = np.zeros((2 * hold + 1, 3))
    source[-1, 0] = 0.005
    receiver = np.tile([2.0, 0.0, 0.0], (len(source), 1))

    distance, retarded = _solve(source, receiver, sample_rate)

    expected = _oracle(source, receiver, np.arange(len(source)) / sample_rate,
                       sample_rate, 240.0)
    np.testing.assert_allclose(distance, expected, rtol=3.0e-13, atol=1.0e-14)
    np.testing.assert_allclose(
        retarded, np.arange(len(source)) / sample_rate - expected / C_AIR,
        rtol=0.0, atol=3.0e-15)


def test_held_track_still_rejects_supersonic_physical_motion():
    hold = 1600
    source = np.zeros((3 * hold, 3))
    source[:, 0] = np.repeat([0.0, 12.0, 24.0], hold)
    receiver = np.tile([1.0, 0.0, 0.0], (len(source), 1))

    with pytest.raises(RetardedTimeError, match="subsonic"):
        _solve(source, receiver)


def test_forced_bisection_handles_fast_source(monkeypatch):
    monkeypatch.setattr(retarded_time, "_FIXED_POINT_LIMIT", 0)
    sample_rate = 48_000.0
    times, source = _linear_track(0.0, 0.9 * C_AIR, 16, sample_rate)
    receiver = np.tile([2.0, 0.0, 0.0], (16, 1))
    distance, retarded = _solve(source, receiver, sample_rate)
    expected = _oracle(source, receiver, times, sample_rate, 0.9 * C_AIR)
    np.testing.assert_allclose(distance, expected, rtol=3.0e-13, atol=1.0e-14)
    np.testing.assert_allclose(
        retarded, times - expected / C_AIR, rtol=0.0, atol=3.0e-15)


def test_invalid_fallback_bracket_fails_explicitly(monkeypatch):
    monkeypatch.setattr(retarded_time, "_FIXED_POINT_LIMIT", 0)
    times = np.array([0.0])
    source = np.zeros((1, 3))
    receiver = np.array([[1.0, 0.0, 0.0]])
    with pytest.raises(RetardedTimeError, match="bracket"):
        solve_retarded_geometry(
            lambda _values: np.array([[100.0, 0.0, 0.0]]),
            lambda values: np.broadcast_to(receiver[0], values.shape + (3,)),
            times, 48_000.0, source, receiver)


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


def test_long_track_is_deterministic_and_matches_oracle():
    sample_rate = 1000.0
    times, receiver = _linear_track(0.23, 20.0, 21_600, sample_rate)
    receiver[:, 1:] = (-0.17, 0.94)
    source = np.zeros_like(receiver)
    first = _solve(source, receiver, sample_rate)
    second = _solve(source, receiver, sample_rate)
    for left, right in zip(first, second):
        np.testing.assert_array_equal(left, right)
    distance, retarded = first
    indices = np.array([0, 1, 140, 141, 142, 143, 144, 1_000,
                        10_799, 21_598, 21_599])
    expected = _oracle(
        source, receiver, times[indices], sample_rate, 0.0)
    np.testing.assert_allclose(
        distance[indices], expected, rtol=2.0e-13, atol=1.0e-14)
    np.testing.assert_allclose(
        retarded[indices], times[indices] - expected / C_AIR,
        rtol=0.0, atol=3.0e-15)
