"""Small-data contracts for CUDA geometry-to-projection direct chains."""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics import (
    radiation_device, radiation_geometry_device as device_geometry,
    radiation_geometry_warp as geometry,
    radiation_moving_geometry_warp as moving,
)
from sensetwin.sensors.audio.pbr_engine.physics.posed_geometry import (
    _TrackGeometry,
)
from sensetwin.sensors.audio.pbr_engine.physics.posed_track import pose_track


@pytest.fixture
def cuda_runtime():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    warp = pytest.importorskip("warp")
    if warp.get_cuda_device_count() < 1:
        pytest.skip("Warp has no CUDA device")
    return torch, warp


def _moving_problem():
    angles = np.linspace(0.0, 0.03, 5)
    positions = np.column_stack((angles, 0.002 * np.sin(angles), angles))
    quaternions = np.column_stack((np.sin(angles / 2.0), np.zeros_like(angles),
                                   np.zeros_like(angles),
                                   np.cos(angles / 2.0)))
    track = pose_track(np.column_stack((positions, quaternions)))
    points = np.array([[0.0, 0.0, 0.0], [0.02, -0.01, 0.03],
                       [0.01, 0.02, -0.01]])
    receivers = np.array([[0.1, 0.2, 0.3], [0.12, 0.18, 0.31],
                          [0.09, 0.22, 0.29], [0.11, 0.19, 0.32]])
    times = np.array([-0.004, 0.0, 0.004, 0.008])

    def receiver_at(values):
        delta = np.column_stack((values * 0.05, values * -0.02,
                                 np.full_like(values, 0.001)))
        return receivers + delta

    geometry = _TrackGeometry(track, times, receiver_at(times), 1000.0)
    return points, receivers, times, receiver_at, 1000.0, geometry


def _static_problem():
    points = np.array([[0.0, 0.0, 0.0], [0.2, -0.1, 0.3],
                       [-0.4, 0.2, 0.1]])
    receivers = np.array([[0.0, 1.0, 0.0], [0.1, 1.2, -0.2],
                          [-0.2, 1.4, 0.3]])
    times = np.array([-0.01, 0.0, 0.01])
    return points, receivers, times, lambda values: receivers.copy(), 1000.0


def _projection_inputs(nodes, full):
    rng = np.random.default_rng(812)
    rows = 2 if full else 3
    return (np.array([180.0, 440.0, 920.0]),
            rng.uniform(0.01, 0.2, nodes),
            rng.normal(size=(rows, nodes))
            + 1j * rng.normal(size=(rows, nodes)))


def _distance(kind):
    if kind == "static":
        args = _static_problem()
        handle = device_geometry.static_distance_device(*args)
        expected = geometry.cpu_static_distance(*args)
        return handle, expected
    args = _moving_problem()
    handle = device_geometry.moving_distance_device(*args)
    expected = geometry.cpu_tracked_distance(*args)
    return handle, expected


def torch_float64(cuda_runtime):
    return cuda_runtime[0].float64


def torch_int32(cuda_runtime):
    return cuda_runtime[0].int32


def _assert_distance(cuda_runtime, handle, expected):
    assert isinstance(handle, device_geometry.DeviceDistance)
    assert handle.distances.is_cuda and handle.flags.is_cuda
    assert handle.distances.dtype == torch_float64(cuda_runtime)
    assert handle.flags.dtype == torch_int32(cuda_runtime)
    assert handle.distances.shape == handle.flags.shape == expected.shape
    assert handle.validate() is handle
    np.testing.assert_allclose(handle.distances.cpu().numpy(), expected,
                               rtol=3e-13, atol=3e-14)


@pytest.mark.parametrize("kind", ["static", "moving"])
def test_distance_matches_cpu(cuda_runtime, kind):
    handle, expected = _distance(kind)
    _assert_distance(cuda_runtime, handle, expected)


@pytest.mark.parametrize("kind", ["static", "moving"])
@pytest.mark.parametrize("full_modes", [False, True])
def test_direct_chain_matches_explicit_projection(cuda_runtime, kind,
                                                  full_modes):
    handle, expected = _distance(kind)
    frequencies, weights, modes = _projection_inputs(
        expected.shape[0], full_modes)
    expected_track = radiation_device.project_nodes_device(
        expected.T, frequencies, weights, modes,
        full_modes=full_modes).to_host()
    args = {"static": _static_problem,
            "moving": _moving_problem}[kind]()
    project = {"static": device_geometry.project_static_device,
               "moving": device_geometry.project_moving_device}[kind]
    actual = project(*args, frequencies, weights, modes,
                     full_modes=full_modes)
    track, actual_handle = actual
    assert track.mode_kind == ("full" if full_modes else "diagonal")
    assert track.stream == handle.stream == torch_stream(cuda_runtime)
    np.testing.assert_allclose(actual_handle.to_host(), expected,
                               rtol=3e-13, atol=3e-14)
    np.testing.assert_allclose(track.to_host(), expected_track,
                               rtol=3e-13, atol=3e-14)


def torch_stream(cuda_runtime):
    torch, _ = cuda_runtime
    return torch.cuda.current_stream(torch.device("cuda"))


@contextmanager
def _forbid_transfer_or_global_sync(monkeypatch, torch, warp):
    def forbidden(*args, **kwargs):
        raise AssertionError("direct chain transferred or globally synced")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "cpu", forbidden)
        patch.setattr(torch.Tensor, "numpy", forbidden)
        patch.setattr(torch.cuda, "synchronize", forbidden)
        patch.setattr(warp, "synchronize", forbidden)
        patch.setattr(warp, "synchronize_stream", forbidden)
        yield


@pytest.mark.parametrize("kind", ["static", "moving"])
def test_chain_has_cuda_outputs_and_no_transfer_or_global_sync(
        cuda_runtime, monkeypatch, kind):
    torch, warp = cuda_runtime
    args = {"static": _static_problem,
            "moving": _moving_problem}[kind]()
    frequencies, weights, modes = _projection_inputs(len(args[0]), True)
    pointers = []

    def capture_project(distances, *values, **kwargs):
        pointers.append(distances.data_ptr())
        return original_project(distances, *values, **kwargs)

    original_project = radiation_device.project_nodes_device
    monkeypatch.setattr(radiation_device, "project_nodes_device",
                        capture_project)
    project = {"static": device_geometry.project_static_device,
               "moving": device_geometry.project_moving_device}[kind]
    with _forbid_transfer_or_global_sync(monkeypatch, torch, warp):
        track, handle = project(*args, frequencies, weights, modes,
                                full_modes=True)
    assert pointers == [handle.distances.data_ptr()]
    assert handle.flags.data_ptr() != pointers[0]
    outputs = [track.real, track.imag, handle.distances, handle.flags]
    assert all(value.is_cuda for value in outputs)
    assert len({value.data_ptr() for value in outputs}) == len(outputs)


def test_flags_validate_rejects_invalid_static_geometry(cuda_runtime):
    points, receivers, times, receiver_at, sample_rate = _static_problem()
    receivers = receivers.copy()
    receivers[0] = points[1]
    receiver_at = lambda values: receivers.copy()
    handle = device_geometry.static_distance_device(
        points, receivers, times, receiver_at, sample_rate)
    with pytest.raises(ValueError, match="invalid distances"):
        handle.validate()


def test_missing_cuda_has_clear_error(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        device_geometry.static_distance_device(*_static_problem())
