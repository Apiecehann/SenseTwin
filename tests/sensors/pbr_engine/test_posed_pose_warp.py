"""Small-data CPU/GPU parity for optional fixed-grid Warp pose sampling."""
from __future__ import annotations

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.posed_pose_warp import (
    pose_at as warp_pose_at,
)
from sensetwin.sensors.audio.pbr_engine.physics.posed_track import (
    pose_at as cpu_pose_at, pose_track,
)


def _gpu_available():
    try:
        import torch
        import warp as wp
    except (ImportError, OSError):
        return False
    return torch.cuda.is_available() and wp.get_cuda_device_count() > 0


@pytest.fixture(params=["cpu", "warp"])
def backend(request):
    if request.param == "warp" and not _gpu_available():
        pytest.skip("CUDA Warp runtime unavailable")
    return request.param


def _assert_parity(track, times, sample_rate, backend):
    expected = cpu_pose_at(track, times, sample_rate)
    limit = 0 if backend == "warp" else 1024
    actual = warp_pose_at(track, times, sample_rate, min_elements=limit)
    for got, want in zip(actual, expected):
        assert got.shape == np.shape(times) + (want.shape[-1],)
        assert got.dtype == np.float64
        assert got.flags.writeable
        np.testing.assert_allclose(got, want, rtol=0.0, atol=3.0e-14)
    return actual


def _moving_track():
    angles = np.linspace(0.0, 1.7, 9)
    positions = np.column_stack((np.sin(angles), np.cos(angles), angles))
    quaternions = np.column_stack((
        np.sin(angles / 2.0), np.zeros_like(angles),
        np.zeros_like(angles), np.cos(angles / 2.0)))
    quaternions[1::2] *= -1.0
    return pose_track(np.column_stack((positions, quaternions)))


def test_random_moving_track_matches_cpu(backend):
    rng = np.random.default_rng(20261213)
    quaternions = rng.normal(size=(13, 4))
    quaternions /= np.linalg.norm(quaternions, axis=1, keepdims=True)
    track = pose_track(np.column_stack((rng.normal(size=(13, 3)),
                                       quaternions)))
    times = rng.uniform(-2.0, 15.0, size=(3, 7))
    _assert_parity(track, times, 1.0, backend)


@pytest.mark.parametrize("count", [1, 8])
def test_constant_whole_track_matches_cpu(backend, count):
    pose = np.array([1.0, -2.0, 3.0, 0.0, 0.0, 0.0, -1.0])
    track = pose_track(np.tile(pose, (count, 1)))
    times = np.array([[-4.0, 0.0, 0.5], [1.0, 8.0, 20.0]])
    _assert_parity(track, times, 2.0, backend)
    actual = warp_pose_at(track, times, 2.0, min_elements=0)
    np.testing.assert_array_equal(actual[1], np.broadcast_to(
        pose[3:], times.shape + (4,)))


def test_constant_and_sign_flipped_segments_match_cpu(backend):
    first = np.array([0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 1.0])
    second = np.array([4.0, 5.0, 6.0, 0.0, 0.0,
                       np.sqrt(0.5), np.sqrt(0.5)])
    third = np.array([7.0, 8.0, 9.0, 0.0, np.sqrt(0.5), 0.0,
                      np.sqrt(0.5)])
    flipped = second.copy()
    flipped[3:] *= -1.0
    track = pose_track(np.array([first, first, flipped, second,
                                 third, third]))
    times = np.array([[-1.0, 0.25, 1.0], [1.5, 2.5, 5.5]])
    position, quaternion = _assert_parity(track, times, 1.0, backend)
    np.testing.assert_array_equal(quaternion[0, 2], first[3:])
    np.testing.assert_array_equal(quaternion[1, 1], flipped[3:])
    np.testing.assert_array_equal(position[1, 1], second[:3])
    np.testing.assert_array_equal(position[0, 0], track[0, :3])
    np.testing.assert_array_equal(position[1, 2], track[-1, :3])
    np.testing.assert_allclose(quaternion[0, 0], track[0, 3:],
                               rtol=0.0, atol=3.0e-14)
    np.testing.assert_allclose(quaternion[1, 2], track[-1, 3:],
                               rtol=0.0, atol=3.0e-14)


@pytest.mark.parametrize("times", [
    np.array([-3.0, -1.0, -0.25]),
    np.array([7.25, 9.0, 20.0]),
    np.array([[-2.0, -0.5, 0.0], [8.0, 10.0, 30.0]]),
])
def test_negative_and_beyond_end_match_cpu(backend, times):
    track = _moving_track()
    position, quaternion = _assert_parity(track, times, 1.0, backend)
    for mask, endpoint in ((times < 0.0, track[0]),
                           (times > len(track) - 1, track[-1])):
        if not np.any(mask):
            continue
        np.testing.assert_array_equal(position[mask], np.broadcast_to(
            endpoint[:3], (np.count_nonzero(mask), 3)))
        np.testing.assert_allclose(quaternion[mask], np.broadcast_to(
            endpoint[3:], (np.count_nonzero(mask), 4)),
            rtol=0.0, atol=3.0e-14)


def test_exact_integer_boundaries_use_right_segments(backend):
    track = _moving_track()
    times = np.arange(10, dtype=np.float64) / 2.0
    _, quaternion = _assert_parity(track, times, 2.0, backend)
    for index in range(len(track) - 1):
        np.testing.assert_allclose(
            quaternion[index], track[index, 3:], rtol=0.0, atol=3.0e-14)


@pytest.mark.parametrize("shape", [(), (0,), (2, 0, 3)])
def test_scalar_and_empty_times_match_cpu(backend, shape):
    times = np.full(shape, 0.25)
    _assert_parity(_moving_track(), times, 1.0, backend)


def test_empty_track_raises_same_error(backend):
    with pytest.raises(ValueError, match="at least one sample"):
        warp_pose_at(np.empty((0, 7)), np.array([0.0]), 1.0,
                     min_elements=0)


def test_small_workload_uses_cpu_without_loading_runtime(monkeypatch):
    from sensetwin.sensors.audio.pbr_engine.physics import posed_pose_warp

    def forbidden():
        raise AssertionError("small work must not load Warp")

    monkeypatch.setattr(posed_pose_warp, "_load_runtime", forbidden)
    track = _moving_track()
    times = np.array([0.25])
    np.testing.assert_array_equal(
        warp_pose_at(track, times, 1.0)[0], cpu_pose_at(track, times, 1.0)[0])


def test_constant_whole_track_skips_runtime_even_for_large_work(monkeypatch):
    from sensetwin.sensors.audio.pbr_engine.physics import posed_pose_warp

    def forbidden():
        raise AssertionError("fixed track must not load Warp")

    monkeypatch.setattr(posed_pose_warp, "_load_runtime", forbidden)
    track = pose_track(np.tile(_moving_track()[0], (8, 1)))
    times = np.zeros(2048)
    position, quaternion = warp_pose_at(track, times, 1.0, min_elements=0)
    np.testing.assert_array_equal(position, np.broadcast_to(
        track[0, :3], times.shape + (3,)))
    np.testing.assert_array_equal(quaternion, np.broadcast_to(
        track[0, 3:], times.shape + (4,)))


def test_missing_cuda_runtime_does_not_use_cpu(monkeypatch):
    from sensetwin.sensors.audio.pbr_engine.physics import posed_pose_warp

    def forbidden(*args):
        raise AssertionError("GPU routine must not run without CUDA")

    monkeypatch.setattr(
        posed_pose_warp, "_load_runtime",
        lambda: (_ for _ in ()).throw(RuntimeError("CUDA unavailable")))
    monkeypatch.setattr(
        posed_pose_warp, "_cpu_pose_at",
        lambda *args: pytest.fail("CUDA failure used CPU poses"))
    monkeypatch.setattr(posed_pose_warp, "_gpu_pose_at", forbidden)
    track = _moving_track()
    times = np.linspace(-1.0, 10.0, 32)
    with pytest.raises(RuntimeError, match="backend=warp device=cuda") as error:
        warp_pose_at(track, times, 1.0, min_elements=0)
    assert "CUDA unavailable" in str(error.value)
