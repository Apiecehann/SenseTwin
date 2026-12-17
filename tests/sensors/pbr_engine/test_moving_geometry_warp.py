"""CPU/native parity for moving-source posed retarded geometry."""
from __future__ import annotations

import ctypes as C
from contextlib import contextmanager
import os
from pathlib import Path

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics import (
    radiation_geometry_warp, radiation_moving_geometry_warp as moving,
    radiation_track,
)
from sensetwin.sensors.audio.pbr_engine.physics.posed_geometry import (
    _TrackGeometry,
)
from sensetwin.sensors.audio.pbr_engine.physics.posed_track import pose_track
from sensetwin.sensors.audio.pbr_engine.physics.retarded_time import (
    RetardedTimeError,
)
from sensetwin.sensors.audio.pbr_engine.render.native_batch import NativeBatch

ROOT = Path(__file__).resolve().parents[3]
CANDIDATES = ((Path(os.environ["PBR_NATIVE_LIB"]),)
              if os.environ.get("PBR_NATIVE_LIB") else
              (ROOT / "build/native-tbb-moving-production/Release/"
               "pbr_principled.dll",))


@pytest.fixture(params=CANDIDATES, ids=lambda path: path.parent.parent.name)
def native_batch(request):
    path = request.param
    if not path.is_file():
        pytest.skip("native moving-distance library not available")
    return NativeBatch(C.CDLL(str(path)))


def _geometry(track):
    world = np.array([0.01, -0.02, 0.03])
    return _TrackGeometry(track, np.array([0.0]), world, 1000.0)


def _problem(track=None, point_count=2):
    if track is None:
        angles = np.linspace(0.0, 0.03, 5)
        positions = np.column_stack((angles, 0.002 * np.sin(angles), angles))
        quaternions = np.column_stack((
            np.sin(angles / 2.0), np.zeros_like(angles),
            np.zeros_like(angles), np.cos(angles / 2.0)))
        track = pose_track(np.column_stack((positions, quaternions)))
    points = np.array([[0.0, 0.0, 0.0], [0.02, -0.01, 0.03]])[:point_count]
    receivers = np.array([[0.1, 0.2, 0.3], [0.12, 0.18, 0.31],
                          [0.09, 0.22, 0.29], [0.11, 0.19, 0.32]])
    times = np.array([-0.004, 0.0, 0.004, 0.008])

    def receiver_at(values):
        delta = np.column_stack((values * 0.05, values * -0.02,
                                 np.full_like(values, 0.001)))
        return receivers + delta

    geometry = _geometry(track)
    geometry.times = times.copy()
    geometry.world = receiver_at(times)
    return points, receivers, times, receiver_at, geometry


def _assert_parity(problem, native_batch, *, sample_rate=1000.0, **kwargs):
    points, receivers, times, receiver_at, geometry = problem
    geometry.sample_rate = sample_rate
    with moving.native_batch_scope(native_batch):
        actual = moving.moving_distance(
            points, receivers, times, receiver_at, sample_rate, geometry,
            **kwargs)
    assert actual is not None
    expected = radiation_geometry_warp.cpu_tracked_distance(
        points, receivers, times, receiver_at, sample_rate, geometry)
    expected = np.maximum(expected, kwargs.get("minimum_distance", 0.0))
    assert actual.dtype == np.float64
    assert actual.flags.writeable
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)
    return actual


@contextmanager
def numpy_moving_geometry():
    """Explicitly select the CPU reference through the production seam."""
    original = moving.dispatch_moving_distance

    def dispatch(*args, **kwargs):
        kwargs["backend"] = "numpy"
        return original(*args, **kwargs)

    moving.dispatch_moving_distance = dispatch
    try:
        yield
    finally:
        moving.dispatch_moving_distance = original


def _pose_jump_problem(samples):
    poses = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], (961, 1))
    poses[960, 0] = 0.005
    track = pose_track(poses)
    times = np.asarray(samples, dtype=np.float64) / 48000.0
    receivers = np.broadcast_to([2.0, 0.0, 0.0], (len(times), 3)).copy()

    def receiver_at(values):
        return np.broadcast_to([2.0, 0.0, 0.0], values.shape + (3,)).copy()

    geometry = _TrackGeometry(track, times, receivers, 48000.0)
    return np.zeros((1, 3)), receivers, times, receiver_at, geometry


@pytest.mark.parametrize("samples", [np.arange(1240), np.array([959, 960])])
def test_pose_jump_uses_full_track_bound_without_flags(native_batch, samples):
    _assert_parity(_pose_jump_problem(samples), native_batch,
                   sample_rate=48000.0)


def test_native_samples_receiver_without_world_current(native_batch):
    problem = list(_problem())
    expected = radiation_geometry_warp.cpu_tracked_distance(
        *problem[:4], 1000.0, problem[4])
    calls = []
    sampler = problem[3]

    def receiver_at(values):
        calls.append(values.copy())
        return sampler(values)

    def forbidden_current(*_args):
        raise AssertionError("native path materialized world current positions")

    problem[3] = receiver_at
    problem[4].current = forbidden_current
    with moving.native_batch_scope(native_batch):
        actual = moving.moving_distance(
            *problem[:4], 1000.0, problem[4])
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0], problem[2])


def test_constant_pose_and_receiver_match_cpu(native_batch):
    pose = np.array([0.01, -0.02, 0.03, 0.0, 0.0, 0.0, -1.0])
    track = pose_track(np.tile(pose, (6, 1)))
    problem = list(_problem(track))
    problem[0] = problem[0][1:]
    problem[3] = lambda values: np.broadcast_to(
        problem[1][0], values.shape + (3,)).copy()
    problem[4].world = problem[3](problem[2])
    _assert_parity(problem, native_batch, minimum_distance=2.0)


def test_constant_and_sign_flipped_seam_match_cpu(native_batch):
    first = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    second = np.array([0.003, 0.0, 0.0, 0.0, 0.0,
                       np.sqrt(0.5), np.sqrt(0.5)])
    flipped = second.copy()
    flipped[3:] *= -1.0
    track = pose_track(np.array([first, first, flipped, second]))
    _assert_parity(_problem(track), native_batch)


def test_negative_retarded_times_match_cpu(native_batch):
    problem = list(_problem())
    problem[2] = np.array([-0.02, -0.01, -0.005])
    problem[1] = problem[1][:3]
    problem[3] = lambda values: problem[1].copy()
    problem[4].times = problem[2].copy()
    problem[4].world = problem[3](problem[2])
    _assert_parity(problem, native_batch)


def test_near_speed_source_uses_bisection_and_matches_cpu(native_batch):
    track = pose_track(np.array([
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [0.0085, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [0.017, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    ]))
    _assert_parity(_problem(track), native_batch, sample_rate=20000.0)


def test_minimum_distance_does_not_hide_retarded_zero(native_batch):
    receiver = np.array([[0.1, 0.2, 0.3]])
    times = np.array([0.0005])
    track = pose_track(np.array([
        [0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0],
        [0.4, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0],
    ]))
    geometry = _TrackGeometry(track, times, receiver, 1000.0)
    points = np.zeros((1, 3))
    sampler = lambda values: receiver.copy()
    with moving.native_batch_scope(native_batch):
        with pytest.raises(RuntimeError, match="backend=native device=cpu"):
            moving.moving_distance(
                points, receiver, times, sampler, 1000.0, geometry,
                minimum_distance=2.0)
    with pytest.raises(ValueError):
        radiation_geometry_warp.cpu_tracked_distance(
            points, receiver, times, sampler, 1000.0, geometry)


@pytest.mark.parametrize("kind", ["zero", "nonfinite"])
def test_invalid_current_geometry_requests_cpu(native_batch, kind):
    problem = list(_problem())
    world = problem[3](problem[2])
    pose = np.array([[world[0, 0], world[0, 1], world[0, 2],
                      0.0, 0.0, 0.0, 1.0]])
    problem[4] = _TrackGeometry(
        pose, problem[4].times.copy(), world, 1000.0)
    if kind == "nonfinite":
        problem[0] = problem[0].copy()
        problem[0][0, 0] = np.nan
    with moving.native_batch_scope(native_batch):
        if kind == "nonfinite":
            with pytest.raises(ValueError):
                moving.moving_distance(
                    problem[0], problem[1], problem[2], problem[3],
                    1000.0, problem[4])
        else:
            with pytest.raises(RuntimeError, match="backend=native device=cpu"):
                moving.moving_distance(
                    problem[0], problem[1], problem[2], problem[3],
                    1000.0, problem[4])
    with pytest.raises(ValueError):
        radiation_geometry_warp.cpu_tracked_distance(
            problem[0], problem[1], problem[2], problem[3], 1000.0,
            problem[4])


def test_track_dispatch_uses_native_then_explicit_cpu(native_batch, monkeypatch):
    problem = _problem()
    calls = []
    original = moving.moving_distance

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(moving, "moving_distance", counted)
    with moving.native_batch_scope(native_batch):
        actual = radiation_track._retarded_distance(
            problem[0], problem[1], problem[2], problem[3], 1000.0,
            problem[4])
    expected = radiation_geometry_warp.cpu_tracked_distance(
        problem[0], problem[1], problem[2], problem[3], 1000.0, problem[4])
    assert calls
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)
    monkeypatch.setattr(moving, "moving_distance", lambda *a, **k: None)
    fallback = moving.dispatch_moving_distance(
        problem[0], problem[1], problem[2], problem[3], 1000.0, problem[4],
        backend="numpy")
    np.testing.assert_allclose(fallback, expected, rtol=3e-13, atol=3e-14)


def test_supersonic_source_requests_cpu_rejection(native_batch):
    track = pose_track(np.array([
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    ]))
    times = np.array([0.0, 0.001])
    receivers = np.tile([2.0, 0.0, 0.0], (2, 1))
    sampler = lambda values: receivers.copy()
    geometry = _TrackGeometry(track, times, receivers, 1000.0)
    points = np.zeros((1, 3))
    with moving.native_batch_scope(native_batch):
        assert moving.moving_distance(
            points, receivers, times, sampler, 1000.0, geometry) is None
    with pytest.raises(RetardedTimeError, match="subsonic"):
        radiation_geometry_warp.cpu_tracked_distance(
            points, receivers, times, sampler, 1000.0, geometry)


def test_unsupported_geometry_returns_none(native_batch):
    problem = _problem()
    with moving.native_batch_scope(native_batch):
        assert moving.moving_distance(
            problem[0], problem[1], problem[2], problem[3], 1000.0,
            object()) is None


def test_dispatch_without_native_executor_is_diagnostic():
    problem = _problem()
    with pytest.raises(RuntimeError, match="backend=native device=cpu") as error:
        moving.dispatch_moving_distance(*problem[:4], 1000.0, problem[4])
    assert "native executor is not bound" in str(error.value)
