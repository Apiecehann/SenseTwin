"""Small-data contracts for CUDA component gain and representative delay."""
from __future__ import annotations

import subprocess
import sys
from contextlib import contextmanager

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR
from sensetwin.sensors.audio.pbr_engine.physics import (
    radiation_component_device as component,
    radiation_geometry_device as device_geometry,
    radiation_geometry_warp as geometry,
    radiation_track,
)
from test_moving_geometry_warp import numpy_moving_geometry
from sensetwin.sensors.audio.pbr_engine.physics.posed_geometry import (
    _TrackGeometry,
)
from sensetwin.sensors.audio.pbr_engine.physics.posed_track import pose_track
from sensetwin.sensors.audio.pbr_engine.physics.radiation_device import (
    DeviceGainTrack,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation_surfaces import (
    _Surface,
)


@pytest.fixture
def cuda_runtime():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    warp = pytest.importorskip("warp")
    if warp.get_cuda_device_count() < 1:
        pytest.skip("Warp has no CUDA device")
    return torch, warp


def _problem(kind):
    if kind == "moving":
        return _moving_problem()
    return _static_problem()


def _static_problem():
    points = np.array([[0.0, 0.0, 0.0], [0.2, -0.1, 0.3],
                       [-0.4, 0.2, 0.1]])
    receivers = np.array([[0.0, 1.0, 0.0], [0.1, 1.2, -0.2],
                          [-0.2, 1.4, 0.3]])
    times = np.array([-0.01, 0.0, 0.01])
    return points, receivers, times, lambda values: receivers.copy(), 1000.0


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

    track_geometry = _TrackGeometry(track, times, receiver_at(times), 1000.0)
    return points, receivers, times, receiver_at, 1000.0, track_geometry


def _surface(points, rows=2):
    rng = np.random.default_rng(912)
    weights = rng.uniform(0.01, 0.2, len(points))
    weights[1] *= -1.0
    modes = rng.normal(size=(rows, len(points)))
    modes = modes + 1j * rng.normal(size=modes.shape)
    return _Surface(points, weights, modes, prefactor=0.75 - 0.4j)


def _case(kind, rows=2):
    args = _problem(kind)
    frequencies = np.array([180.0, 440.0, 920.0])
    rng = np.random.default_rng(73)
    block = rng.normal(size=(len(frequencies), rows))
    block = block + 1j * rng.normal(size=block.shape)
    scale = np.linspace(0.3, 1.7, rows)
    return _surface(args[0], rows), args, frequencies, block, scale


def _device_distance(kind, args):
    builders = {"static": device_geometry.static_distance_device,
                "moving": device_geometry.moving_distance_device}
    return builders[kind](*args)


def _cpu_distance(kind, args):
    if kind == "moving":
        return geometry.cpu_tracked_distance(*args)
    return geometry.cpu_static_distance(*args)


def _expected_gain(surface, args, frequencies, block, scale):
    track_geometry = args[5] if len(args) == 6 else None
    with numpy_moving_geometry():
        full = radiation_track._project_surface(
            surface, frequencies, args[1], args[3], args[4], len(args[2]),
            track_geometry=track_geometry)
    return np.einsum("ftm,fm->mt", full, block) * scale[:, None]


def _expected_delay(distances, weights, sample_rate, rows):
    magnitude = np.abs(weights)
    if magnitude.sum() > np.finfo(np.float64).eps:
        representative = (distances * magnitude[:, None]).sum(axis=0)
        representative = representative / magnitude.sum()
    else:
        representative = distances.min(axis=0)
    delay = representative * sample_rate / C_AIR
    return np.broadcast_to(delay, (rows, len(delay)))


def _assert_outputs(torch, outputs, rows, samples):
    assert all(value.is_cuda for value in outputs)
    assert all(value.dtype == torch.float64 for value in outputs)
    assert all(value.shape == (rows, samples) for value in outputs)


@pytest.mark.parametrize("kind", ["static", "moving"])
def test_gain_matches_cpu_full_projection(cuda_runtime, kind):
    torch, _ = cuda_runtime
    surface, args, frequencies, block, scale = _case(kind)
    handle = _device_distance(kind, args)
    outputs = component.component_gain_device(
        surface, frequencies, block, scale, handle, args[4])
    _assert_outputs(torch, outputs, len(scale), len(args[2]))
    torch.cuda.synchronize()
    real, imag, delay = (value.cpu().numpy() for value in outputs)
    expected = _expected_gain(surface, args, frequencies, block, scale)
    np.testing.assert_allclose(real + 1j * imag, expected,
                               rtol=3e-13, atol=3e-14)
    expected_delay = _expected_delay(
        _cpu_distance(kind, args), surface.weights, args[4], len(scale))
    np.testing.assert_allclose(delay, expected_delay,
                               rtol=3e-13, atol=3e-14)


def test_equal_frequency_and_mode_counts_use_full_projection(cuda_runtime):
    torch, _ = cuda_runtime
    surface, args, frequencies, block, scale = _case("static", rows=3)
    handle = _device_distance("static", args)
    real, imag, _ = component.component_gain_device(
        surface, frequencies, block, scale, handle, args[4])
    torch.cuda.synchronize()
    expected = _expected_gain(surface, args, frequencies, block, scale)
    np.testing.assert_allclose((real + 1j * imag).cpu().numpy(), expected,
                               rtol=3e-13, atol=3e-14)


@pytest.mark.parametrize("weights", [
    np.array([0.25, -0.5, 0.75]),
    np.zeros(3),
    np.array([np.finfo(np.float64).eps / 4.0, 0.0, 0.0]),
], ids=["weighted", "zero", "near-zero"])
def test_representative_delay_weighting_and_min_fallback(cuda_runtime,
                                                         weights):
    torch, _ = cuda_runtime
    values = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0],
                       [7.0, 8.0, 9.0]])
    device = torch.device("cuda", torch.cuda.current_device())
    distances = torch.tensor(values, dtype=torch.float64, device=device)
    flags = torch.zeros_like(distances, dtype=torch.int32)
    handle = device_geometry.DeviceDistance(
        distances, flags, device, torch.cuda.current_stream(device))
    surface = _Surface(values[:, :1], weights, np.ones((2, 3)), prefactor=1.0)
    frequencies = torch.tensor([180.0, 440.0], dtype=torch.float64,
                               device=device)
    block = torch.ones((2, 2), dtype=torch.complex128, device=device)
    scale = torch.ones(2, dtype=torch.float64, device=device)
    _, _, delay = component.component_gain_device(
        surface, frequencies, block, scale, handle, 1000.0)
    _assert_outputs(torch, (delay,), 2, 3)
    torch.cuda.synchronize()
    np.testing.assert_allclose(delay.cpu().numpy(),
                               _expected_delay(values, weights, 1000.0, 2),
                               rtol=3e-13, atol=3e-14)


@contextmanager
def _forbid_transfer_or_global_sync(monkeypatch, torch, warp):
    def forbidden(*args, **kwargs):
        raise AssertionError("component gain transferred or globally synced")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "cpu", forbidden)
        patch.setattr(torch.Tensor, "numpy", forbidden)
        patch.setattr(torch.cuda, "synchronize", forbidden)
        patch.setattr(warp, "synchronize", forbidden)
        patch.setattr(warp, "synchronize_stream", forbidden)
        patch.setattr(warp, "synchronize_device", forbidden)
        patch.setattr(DeviceGainTrack, "to_host", forbidden)
        patch.setattr(device_geometry.DeviceDistance, "to_host", forbidden)
        patch.setattr(device_geometry.DeviceDistance, "validate", forbidden)
        yield


def test_no_host_gain_track_sync_and_distinct_outputs(cuda_runtime,
                                                      monkeypatch):
    torch, warp = cuda_runtime
    surface, args, frequencies, block, scale = _case("static")
    device = torch.device("cuda", torch.cuda.current_device())
    cuda_surface = _Surface(
        torch.tensor(surface.points, dtype=torch.float64, device=device),
        torch.tensor(surface.weights, dtype=torch.float64, device=device),
        torch.tensor(surface.modes, dtype=torch.complex128, device=device),
        surface.prefactor)
    frequencies = torch.tensor(frequencies, dtype=torch.float64, device=device)
    block = torch.tensor(block, dtype=torch.complex128, device=device)
    scale = torch.tensor(scale, dtype=torch.float64, device=device)
    pointers = [value.data_ptr() for value in
                (frequencies, block, scale, cuda_surface.weights,
                 cuda_surface.modes)]
    shapes, launches = [], []
    original_buffers, original_launch = component._buffers, component._launch

    def buffers(*args):
        result = original_buffers(*args)
        shapes.append(tuple(value.shape for value in result.values()))
        return result

    def launch(*args, **kwargs):
        launches.append(args[1].accumulate_component_partials.key)
        return original_launch(*args, **kwargs)

    monkeypatch.setattr(component, "_buffers", buffers)
    monkeypatch.setattr(component, "_launch", launch)
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        handle = _device_distance("static", args)
        with _forbid_transfer_or_global_sync(monkeypatch, torch, warp):
            outputs = component.component_gain_device(
                cuda_surface, frequencies, block, scale, handle, args[4])
    assert shapes == [((2, 3), (2, 3), (2, 3, 1), (2, 3, 1))]
    assert launches == ["accumulate_component_partials"]
    _assert_outputs(torch, outputs, len(scale), len(args[2]))
    values = (*outputs, frequencies, block, scale, cuda_surface.weights,
              cuda_surface.modes, handle.distances, handle.flags)
    assert len({value.data_ptr() for value in values}) == len(values)
    assert pointers == [value.data_ptr() for value in
                        (frequencies, block, scale, cuda_surface.weights,
                         cuda_surface.modes)]

def test_invalid_distance_flags_fail_on_stream(cuda_runtime):
    code = """
import torch
from sensetwin.sensors.audio.pbr_engine.physics import (
    radiation_component_device as component,
    radiation_geometry_device as geometry,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation_surfaces import (
    _Surface,
)
import numpy as np
device = torch.device('cuda', torch.cuda.current_device())
distances = torch.ones((1, 1), dtype=torch.float64, device=device)
flags = torch.ones((1, 1), dtype=torch.int32, device=device)
handle = geometry.DeviceDistance(
    distances, flags, device, torch.cuda.current_stream(device))
surface = _Surface(np.zeros((1, 3)), np.ones(1), np.ones((1, 1)))
frequency = torch.ones(1, dtype=torch.float64, device=device)
block = torch.ones((1, 1), dtype=torch.complex128, device=device)
scale = torch.ones(1, dtype=torch.float64, device=device)
component.component_gain_device(surface, frequency, block, scale, handle, 1.0)
try:
    torch.cuda.synchronize()
except RuntimeError as error:
    assert 'device-side assert' in str(error)
else:
    raise AssertionError('invalid distance flags were accepted')
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True,
                            text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stderr


def test_missing_cuda_has_clear_error(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="requires CUDA"):
        component.component_gain_device(None, None, None, None, None, None)
