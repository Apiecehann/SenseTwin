"""Pose-track sampling preserves the reference interpolation formulas."""
from __future__ import annotations

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.posed_track import (
    _sample_axes, pose_at, pose_track, slerp,
)


def _reference_slerp(quaternions, samples):
    if len(quaternions) == 1:
        return np.broadcast_to(
            quaternions[0], np.shape(samples) + (4,)).copy()
    samples = np.clip(np.asarray(samples), 0, len(quaternions) - 1)
    indices = np.clip(
        np.searchsorted(np.arange(len(quaternions)), samples, side="right")
        - 1, 0, len(quaternions) - 2)
    starts, ends = quaternions[indices], quaternions[indices + 1]
    same = (np.all(starts == ends, axis=-1)
            | np.all(starts == -ends, axis=-1))
    endpoints = np.where(same[..., None], starts, ends)
    dots = np.sum(starts * ends, axis=-1, keepdims=True)
    signs = np.where(dots < 0.0, -1.0, 1.0)
    ends = ends * signs
    dots = np.clip(dots * signs, -1.0, 1.0)
    omega = np.arccos(dots)
    sine = np.sin(omega)
    linear = np.abs(sine) < 1.0e-12
    safe = np.where(linear, 1.0, sine)
    fraction = (samples - indices)[..., None]
    result = (np.sin((1.0 - fraction) * omega) * starts
              + np.sin(fraction * omega) * ends) / safe
    if np.any(linear):
        result = np.where(
            linear, (1.0 - fraction) * starts + fraction * ends, result)
    result = result / np.linalg.norm(result, axis=-1, keepdims=True)
    return np.where(fraction <= 0.0, starts,
                    np.where(fraction >= 1.0, endpoints, result))


def _reference_pose_at(track, times, sample_rate):
    samples = np.asarray(times, dtype=float) * sample_rate
    position = np.stack([
        np.interp(samples, np.arange(len(track)), track[:, axis])
        for axis in range(3)
    ], axis=-1)
    return position, _reference_slerp(track[:, 3:], samples)


def _moving_track(quaternions):
    positions = np.column_stack((np.linspace(0.0, 10.0, len(quaternions)),
                                 np.sin(np.arange(len(quaternions))),
                                 np.cos(np.arange(len(quaternions)))))
    return pose_track(np.column_stack((positions, quaternions)))


def _times(count):
    values = np.linspace(-1.0, count + 1.0, 37)
    return (values[:-1] + values[1:]).reshape(6, 6) / 2.0


def test_moving_positions_and_constant_rotation_match_reference():
    quaternion = np.array([0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)])
    track = _moving_track(np.tile(quaternion, (8, 1)))
    times = _times(len(track))
    expected_position, expected_quaternion = _reference_pose_at(
        track, times, 1000.0)
    position, actual = pose_at(track, times, 1000.0)
    np.testing.assert_array_equal(position, expected_position)
    np.testing.assert_allclose(
        actual, expected_quaternion, rtol=0.0, atol=2e-15)
    assert actual.shape == times.shape + (4,)
    assert not np.shares_memory(actual, track)


def test_audio_grid_roundoff_does_not_create_intermediate_held_pose():
    track = np.zeros((6, 7))
    track[:, 6] = 1.0
    track[3:, 0] = 1.0
    times = np.arange(6) / 48_000.0

    position, quaternion = pose_at(track, times, 48_000.0)

    np.testing.assert_array_equal(position[:, 0], [0, 0, 0, 1, 1, 1])
    np.testing.assert_array_equal(quaternion[:, 3], np.ones(6))


def test_pose_at_clamps_position_and_quaternion_at_both_endpoints():
    angles = np.linspace(0.0, np.pi / 2.0, 4)
    quaternions = np.column_stack((np.zeros_like(angles), np.zeros_like(angles),
                                   np.sin(angles / 2), np.cos(angles / 2)))
    quaternions[-1] *= -1.0
    track = _moving_track(quaternions)
    times = np.array([[-0.002, -0.000001], [0.004, 0.02]])
    position, quaternion = pose_at(track, times, 1000.0)
    np.testing.assert_array_equal(position[0], np.broadcast_to(
        track[0, :3], (2, 3)))
    np.testing.assert_array_equal(position[1], np.broadcast_to(
        track[-1, :3], (2, 3)))
    np.testing.assert_allclose(quaternion[0], np.broadcast_to(
        track[0, 3:], (2, 4)), rtol=0.0, atol=2.0e-15)
    np.testing.assert_allclose(quaternion[1], np.broadcast_to(
        track[-1, 3:], (2, 4)), rtol=0.0, atol=2.0e-15)


def test_varying_rotations_match_reference_bitwise():
    angles = np.linspace(0.0, np.pi / 2.0, 9)
    quaternions = np.column_stack((np.zeros_like(angles), np.zeros_like(angles),
                                   np.sin(angles / 2), np.cos(angles / 2)))
    quaternions[1::3] = np.column_stack((
        np.sin(angles[1::3] / 2), np.zeros(len(angles[1::3])),
        np.zeros(len(angles[1::3])), np.cos(angles[1::3] / 2)))
    track = _moving_track(quaternions)
    times = _times(len(track))
    expected_position, expected_quaternion = _reference_pose_at(
        track, times, 1000.0)
    position, actual = pose_at(track, times, 1000.0)
    np.testing.assert_array_equal(position, expected_position)
    np.testing.assert_array_equal(actual, expected_quaternion)


def test_sign_flipped_quaternions_preserve_shortest_arc_representation():
    quaternions = np.tile([0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)], (7, 1))
    quaternions[1::2] *= -1.0
    times = np.array([-1.0, 0.0, 0.5, 1.0, 2.5, 6.0, 7.0])
    expected = _reference_slerp(quaternions, times)
    actual = slerp(quaternions, times)
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=2e-15)
    np.testing.assert_array_equal(actual[2], -quaternions[1])


@pytest.mark.parametrize("samples,shape", [
    (0.25, (4,)),
    (np.array([0.25]), (1, 4)),
    (np.array([[0.25, 1.25]]), (1, 2, 4)),
    (np.empty((0, 2)), (0, 2, 4)),
])
def test_single_sample_preserves_shapes(samples, shape):
    quaternion = np.array([0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)])
    actual = slerp(quaternion[None, :], samples)
    assert actual.shape == shape
    np.testing.assert_array_equal(actual, _reference_slerp(
        quaternion[None, :], samples))
    assert actual.flags.writeable


def test_constant_rotation_broadcast_skips_trigonometry(monkeypatch):
    track = _moving_track(np.tile([0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)],
                                 (5, 1)))
    times = _times(len(track))

    def forbidden(*args, **kwargs):
        raise AssertionError("constant rotation must not evaluate trigonometry")

    monkeypatch.setattr(np, "arccos", forbidden)
    monkeypatch.setattr(np, "sin", forbidden)
    position, actual = pose_at(track, times, 1000.0)
    np.testing.assert_array_equal(position[..., 0], np.interp(
        times * 1000.0, np.arange(len(track)), track[:, 0]))
    np.testing.assert_array_equal(actual, np.broadcast_to(
        track[0, 3:], times.shape + (4,)))


def test_piecewise_constant_rotation_retains_exact_interpolation():
    quaternions = np.array([
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)],
        [0.0, 0.0, np.sqrt(0.5), -np.sqrt(0.5)],
        [0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)],
    ])
    times = np.array([-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.5, 5.0])
    actual = slerp(quaternions, times)
    np.testing.assert_allclose(
        actual, _reference_slerp(quaternions, times),
        rtol=0.0, atol=2e-15)
    np.testing.assert_array_equal(actual[0], quaternions[0])
    np.testing.assert_array_equal(actual[-1], quaternions[-1])


@pytest.mark.parametrize("flipped", [False, True])
def test_zoh_segments_return_aligned_starts_without_trigonometry(
        monkeypatch, flipped):
    first = np.array([0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)])
    second = np.array([np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)])
    quaternions = np.array([first, first, first, second, second])
    if flipped:
        quaternions[1::2] *= -1.0
    times = np.array([[-1.0, 0.25, 0.75], [3.25, 3.5, 5.0]])
    indices = np.clip(np.searchsorted(
        np.arange(len(quaternions)), times, side="right") - 1,
        0, len(quaternions) - 2)
    expected = quaternions[indices]
    reference = _reference_slerp(quaternions, times)

    def forbidden(*args, **kwargs):
        raise AssertionError("ZOH segments must not evaluate trigonometry")

    monkeypatch.setattr(np, "arccos", forbidden)
    monkeypatch.setattr(np, "sin", forbidden)
    actual = slerp(quaternions, times)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_allclose(actual, reference, rtol=0.0, atol=2e-15)


def test_mixed_zoh_and_varying_segments_evaluate_only_varying_samples(
        monkeypatch):
    first = np.array([0.0, 0.0, 0.0, 1.0])
    second = np.array([0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)])
    third = np.array([0.0, np.sqrt(0.5), 0.0, np.sqrt(0.5)])
    quaternions = np.array([first, first, second, -third, third, third])
    times = np.array([-1.0, 0.25, 0.75, 1.5, 2.5, 3.5, 4.5, 5.5, 7.0])
    calls = []
    arccos = np.arccos

    def record(value):
        calls.append(value.shape)
        return arccos(value)

    monkeypatch.setattr(np, "arccos", record)
    actual = slerp(quaternions, times)
    assert calls == [(2, 1)]
    np.testing.assert_allclose(
        actual, _reference_slerp(quaternions, times), rtol=0.0, atol=2e-15)
    np.testing.assert_array_equal(actual[2], quaternions[0])
    np.testing.assert_array_equal(actual[5], quaternions[3])
    np.testing.assert_array_equal(actual[6], quaternions[4])


@pytest.mark.parametrize("samples,shape", [
    (1.5, (4,)),
    (np.empty((0, 2)), (0, 2, 4)),
])
def test_piecewise_slerp_preserves_scalar_and_empty_shapes(samples, shape):
    quaternions = np.array([
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)],
        [0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)],
    ])
    actual = slerp(quaternions, samples)
    assert actual.shape == shape
    np.testing.assert_allclose(
        actual, _reference_slerp(quaternions, samples), rtol=0.0, atol=2e-15)


def test_pose_at_zoh_gathers_positions_and_quaternions(monkeypatch):
    first = np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0])
    second = np.array([4.0, 5.0, 6.0, 0.0, 0.0,
                       np.sqrt(0.5), np.sqrt(0.5)])
    track = pose_track(np.array([first, first, second, second]))
    times = np.array([[-1.0, 0.25, 1.25], [1.75, 2.5, 4.0]])
    expected_position, expected_quaternion = _reference_pose_at(
        track, times, 1.0)
    calls = []
    interp = np.interp

    def record(samples, axes, values):
        calls.append(len(samples))
        return interp(samples, axes, values)

    monkeypatch.setattr(np, "interp", record)
    position, quaternion = pose_at(track, times, 1.0)
    assert calls == [2, 2, 2]
    np.testing.assert_array_equal(position, expected_position)
    np.testing.assert_allclose(
        quaternion, expected_quaternion, rtol=0.0, atol=2e-15)
    np.testing.assert_array_equal(quaternion[0, 1], track[0, 3:])
    np.testing.assert_array_equal(quaternion[1, 2], track[2, 3:])


def test_pose_at_all_zoh_skips_interpolation_and_trigonometry(monkeypatch):
    first = np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0])
    second = np.array([4.0, 5.0, 6.0, 0.0, 0.0,
                       np.sqrt(0.5), np.sqrt(0.5)])
    track = pose_track(np.array([first, first, second, second]))
    times = np.array([-1.0, 0.25, 0.75, 2.5, 4.0])

    def forbidden(*args, **kwargs):
        raise AssertionError("ZOH poses must not interpolate")

    monkeypatch.setattr(np, "interp", forbidden)
    monkeypatch.setattr(np, "arccos", forbidden)
    monkeypatch.setattr(np, "sin", forbidden)
    position, quaternion = pose_at(track, times, 1.0)
    indices = np.clip(np.searchsorted(
        np.arange(len(track)), times, side="right") - 1, 0, len(track) - 2)
    np.testing.assert_array_equal(position, track[indices, :3])
    np.testing.assert_array_equal(quaternion, track[indices, 3:])


def test_cached_sample_axes_are_shared_and_immutable():
    _sample_axes.cache_clear()
    first = _sample_axes(8)
    assert _sample_axes(8) is first
    np.testing.assert_array_equal(first, np.arange(8))
    assert first.dtype == np.dtype(int)
    assert not first.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        first[0] = 1


def test_empty_track_validation_is_unchanged():
    with pytest.raises(ValueError, match="at least one sample"):
        pose_at(np.empty((0, 7)), np.array([0.0]), 1000.0)
