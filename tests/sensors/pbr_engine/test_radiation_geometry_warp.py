"""FP64 static-source GPU geometry and authoritative CPU fallback."""
from __future__ import annotations

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics import (
    radiation_diagonal, radiation_geometry_warp as geometry,
    radiation_track, radiation_warp,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation import (
    SurfaceAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation_track import (
    project_aperture_track,
)


@pytest.fixture
def cuda_runtime():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    warp = pytest.importorskip("warp")
    if warp.get_cuda_device_count() < 1:
        pytest.skip("Warp has no CUDA device")
    return radiation_warp._load_runtime() is not None


def _problem():
    points = np.array([[0.0, 0.0, 0.0], [0.2, -0.1, 0.3],
                       [-0.4, 0.2, 0.1]])
    receivers = np.array([[0.0, 1.0, 0.0], [0.1, 1.2, -0.2],
                          [-0.2, 1.4, 0.3]])
    times = np.array([-0.01, 0.0, 0.01])
    return points, receivers, times


def _sampler(receivers):
    return lambda times: receivers.copy()


def _expected(points, receivers):
    offset = points[:, None, :] - receivers[None, :, :]
    return np.sqrt(np.sum(offset * offset, axis=-1))


def test_static_source_moving_receiver_matches_direct_distance(cuda_runtime):
    points, receivers, times = _problem()
    timings = {}
    calls = []

    def receiver_at(values):
        calls.append(values.copy())
        return receivers

    actual = geometry.static_distance(
        points, receivers, times, receiver_at, 1000.0,
        min_elements=0, timings=timings)
    assert actual is not None
    assert actual.shape == (3, 3)
    assert timings["backend"] == "warp"
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0], times)
    np.testing.assert_array_equal(actual, _expected(points, receivers))
    np.testing.assert_array_equal(
        actual, geometry.cpu_static_distance(
            points, receivers, times, receiver_at, 1000.0))


def test_minimum_distance_and_endpoint_times(cuda_runtime):
    points, receivers, _ = _problem()
    times = np.array([-10.0, 0.0, 10.0])
    actual = geometry.static_distance(
        points, receivers, times, _sampler(receivers), 48000.0,
        minimum_distance=2.0, min_elements=0)
    np.testing.assert_array_equal(actual, np.maximum(
        _expected(points, receivers), 2.0))


@pytest.mark.parametrize("kind", ["zero", "nonfinite"])
def test_invalid_geometry_reaches_cpu_solver(cuda_runtime, kind):
    points, receivers, times = _problem()
    receivers = receivers.copy()
    receivers[0] = points[1] if kind == "zero" else np.nan
    actual = geometry.static_distance(
        points, receivers, times, _sampler(receivers), 1000.0,
        min_elements=0)
    assert actual is None
    with pytest.raises(ValueError):
        geometry.cpu_static_distance(
            points, receivers, times, _sampler(receivers), 1000.0)


@pytest.mark.parametrize("nodes,samples", [(0, 3), (3, 0)])
def test_empty_work_falls_back_without_loading_runtime(
        monkeypatch, nodes, samples):
    def forbidden():
        raise AssertionError("empty work loaded the GPU runtime")

    monkeypatch.setattr(radiation_warp, "_load_runtime", forbidden)
    points, receivers, times = _problem()
    points = points[:nodes]
    receivers = receivers[:samples]
    times = times[:samples]
    assert geometry.static_distance(
        points, receivers, times, _sampler(receivers), 1000.0,
        min_elements=0) is None


def test_small_work_falls_back_without_loading_runtime(monkeypatch):
    def forbidden():
        raise AssertionError("small work loaded the GPU runtime")

    monkeypatch.setattr(radiation_warp, "_load_runtime", forbidden)
    points, receivers, times = _problem()
    assert geometry.static_distance(
        points, receivers, times, _sampler(receivers), 1000.0) is None


def test_unavailable_runtime_is_diagnostic_without_cpu_fallback(monkeypatch):
    monkeypatch.setattr(geometry, "_MIN_GPU_ELEMENTS", 0)
    monkeypatch.setattr(
        radiation_warp, "_load_runtime",
        lambda: (_ for _ in ()).throw(RuntimeError("CUDA unavailable")))
    monkeypatch.setattr(
        geometry, "cpu_static_distance",
        lambda *args, **kwargs: pytest.fail("CUDA failure used CPU solver"))
    points, receivers, times = _problem()
    with pytest.raises(RuntimeError, match="backend=warp device=cuda") as error:
        geometry.dispatch_static_distance(
            points, receivers, times, _sampler(receivers), 1000.0)
    assert "CUDA unavailable" in str(error.value)


def test_gpu_exception_is_diagnostic_without_cpu_fallback(monkeypatch):
    def broken(*args):
        raise RuntimeError("simulated CUDA failure")

    monkeypatch.setattr(geometry, "_gpu_distance", broken)
    points, receivers, times = _problem()
    with pytest.raises(RuntimeError, match="backend=warp device=cuda") as error:
        geometry.static_distance(
            points, receivers, times, _sampler(receivers), 1000.0,
            min_elements=0)
    assert "simulated CUDA failure" in str(error.value)


def _aperture():
    points = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0],
                       [0.0, 0.08, 0.0], [0.04, 0.03, 0.01]])
    frequencies = np.array([210.0, 470.0, 830.0])
    return SurfaceAperture(
        points, np.array([0.1, 0.2, 0.3, 0.4]),
        [(float(hz), 0.03) for hz in frequencies],
        lambda index, values: np.cos((index + 1) * values[:, 0]))


def test_track_and_diagonal_actually_dispatch_geometry(
        cuda_runtime, monkeypatch):
    calls = []
    cpu_calls = []
    original = geometry.dispatch_static_distance
    original_cpu = geometry.cpu_static_distance

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    def counted_cpu(*args, **kwargs):
        cpu_calls.append(1)
        return original_cpu(*args, **kwargs)

    monkeypatch.setattr(geometry, "dispatch_static_distance", counted)
    monkeypatch.setattr(geometry, "cpu_static_distance", counted_cpu)
    monkeypatch.setattr(geometry, "_MIN_GPU_ELEMENTS", 0)
    aperture = _aperture()
    frequencies = np.array([210.0, 470.0, 830.0])
    receivers = np.array([[0.3, -0.2 + i * 0.01, 0.9] for i in range(8)])
    sampler = _sampler(receivers)
    full = project_aperture_track(
        aperture, frequencies, receivers, sampler, 1000.0)
    diagonal = radiation_diagonal.project_aperture_diagonal_track(
        aperture, frequencies, receivers, sampler, 1000.0)
    assert calls and not cpu_calls
    monkeypatch.setattr(geometry, "_MIN_GPU_ELEMENTS", 10**30)
    expected_full = radiation_track.project_aperture_track(
        aperture, frequencies, receivers, sampler, 1000.0)
    expected_diagonal = radiation_diagonal.project_aperture_diagonal_track(
        aperture, frequencies, receivers, sampler, 1000.0)
    assert cpu_calls
    np.testing.assert_allclose(full, expected_full, rtol=3e-13, atol=3e-14)
    np.testing.assert_allclose(diagonal, expected_diagonal,
                               rtol=3e-13, atol=3e-14)


def test_track_dispatch_failure_uses_cpu_solver(cuda_runtime, monkeypatch):
    calls = []
    original = geometry.cpu_static_distance

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(geometry, "static_distance", lambda *a, **k: None)
    monkeypatch.setattr(geometry, "cpu_static_distance", counted)
    points, receivers, times = _problem()
    actual = radiation_track._retarded_distance(
        points, receivers, times, _sampler(receivers), 1000.0)
    assert calls
    np.testing.assert_array_equal(actual, _expected(points, receivers))


def test_static_cpu_solver_applies_minimum_distance():
    points, receivers, times = _problem()
    actual = geometry.cpu_static_distance(
        points, receivers, times, _sampler(receivers), 1000.0,
        minimum_distance=2.0)
    assert np.all(actual >= 2.0)
