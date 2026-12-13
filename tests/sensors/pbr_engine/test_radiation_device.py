"""Small-data CUDA contracts for device-only radiation projection."""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR, PI
from sensetwin.sensors.audio.pbr_engine.physics import radiation_device
from sensetwin.sensors.audio.pbr_engine.physics.radiation_device import (
    DeviceGainTrack, project_nodes_device,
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


def _inputs(full=True, complex_modes=True, nodes=131):
    rng = np.random.default_rng(12013)
    distances = rng.uniform(0.4, 3.0, (3, nodes))
    frequencies = np.array([180.0, 440.0, 920.0])
    weights = rng.uniform(0.01, 0.2, nodes)
    rows = 2 if full else len(frequencies)
    modes = rng.normal(size=(rows, nodes))
    if complex_modes:
        modes = modes + 1j * rng.normal(size=modes.shape)
    return distances, frequencies, weights, modes


def _expected(inputs, full):
    distances, frequencies, weights, modes = inputs
    wave = 2.0 * PI * frequencies / C_AIR
    kernel = np.exp(-1j * wave[:, None, None] * distances[None]) / distances
    weighted = kernel * weights[None, None, :]
    if full:
        return np.einsum("rn,ftn->ftr", modes, weighted)
    return np.einsum("fn,ftn->ft", modes, weighted)


def _finish(track, expected):
    assert isinstance(track, DeviceGainTrack)
    assert track.shape == expected.shape
    torch = pytest.importorskip("torch")
    assert track.real.is_cuda and track.imag.is_cuda
    assert track.real.dtype == track.imag.dtype == torch.float64
    assert track.real.shape == track.imag.shape == expected.shape
    assert track.stream == torch.cuda.current_stream(track.device)
    torch.cuda.synchronize()
    actual = track.to_host()
    assert actual.dtype == np.complex128
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)


@pytest.mark.parametrize("complex_modes", [False, True])
@pytest.mark.parametrize("full", [False, True])
def test_numpy_full_and_diagonal_parity(cuda_runtime, full, complex_modes):
    inputs = _inputs(full=full, complex_modes=complex_modes)
    track = project_nodes_device(*inputs)
    _finish(track, _expected(inputs, full=full))


def test_full_rows_equal_frequency_count_are_unambiguous(cuda_runtime):
    inputs = _inputs(full=True)
    frequencies = inputs[1]
    rows = np.tile(inputs[3], (2, 1))[:len(frequencies)]
    inputs = inputs[:3] + (rows,)
    track = project_nodes_device(*inputs, full_modes=True)
    _finish(track, _expected(inputs, full=True))
    diagonal = project_nodes_device(*inputs, full_modes=False)
    _finish(diagonal, _expected(inputs, full=False))


@pytest.mark.parametrize("rows", [1, 2, 4])
def test_diagonal_rejects_wrong_frequency_row_count(cuda_runtime, rows):
    inputs = _inputs(full=True)
    inputs = inputs[:3] + (inputs[3][:1].repeat(rows, axis=0),)
    with pytest.raises(ValueError, match="one row per frequency"):
        project_nodes_device(*inputs, full_modes=False)


def test_cuda_inputs_and_outputs_keep_distinct_data_pointers(cuda_runtime):
    torch, _ = cuda_runtime
    inputs = tuple(torch.as_tensor(value, device="cuda") for value in _inputs())
    pointers = [value.data_ptr() for value in inputs]
    track = project_nodes_device(*inputs)
    _finish(track, _expected(_inputs(), full=True))
    assert [value.data_ptr() for value in inputs] == pointers
    assert track.real.data_ptr() != track.imag.data_ptr()
    assert track.real.data_ptr() not in pointers
    assert track.imag.data_ptr() not in pointers


@contextmanager
def _forbid_transfer_or_global_sync(monkeypatch, torch, warp):
    def forbidden(*args, **kwargs):
        raise AssertionError("projection transferred or globally synchronized")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "cpu", forbidden)
        patch.setattr(torch.Tensor, "numpy", forbidden)
        patch.setattr(torch.cuda, "synchronize", forbidden)
        patch.setattr(warp, "synchronize", forbidden)
        patch.setattr(warp, "synchronize_stream", forbidden)
        yield


def test_projection_has_no_d2h_or_global_sync(cuda_runtime, monkeypatch):
    torch, warp = cuda_runtime
    inputs = tuple(torch.as_tensor(value, device="cuda") for value in _inputs())
    with _forbid_transfer_or_global_sync(monkeypatch, torch, warp):
        track = project_nodes_device(*inputs)
    assert track.real.is_cuda and track.imag.is_cuda
    _finish(track, _expected(_inputs(), full=True))


def test_absolute_phase_uses_distance_in_exponential(cuda_runtime):
    inputs = (np.array([[1.0], [2.0]]), np.array([200.0]),
              np.ones(1), np.ones((1, 1)))
    track = project_nodes_device(*inputs, full_modes=True)
    expected = _expected(inputs, full=True)
    wave = 2.0 * PI * inputs[1] / C_AIR
    np.testing.assert_allclose(expected[..., 0],
                               np.exp(-1j * wave[:, None] * inputs[0].T)
                               / inputs[0].T, rtol=2e-14, atol=2e-15)
    _finish(track, expected)


def test_complex_coordinate_cancellation_is_coherent(cuda_runtime):
    rng = np.random.default_rng(47)
    modes = rng.normal(size=(1, 131)) + 1j * rng.normal(size=(1, 131))
    modes = np.concatenate((modes, -modes), axis=0)
    distances = rng.uniform(0.5, 2.0, (3, 131))
    weights = rng.uniform(0.01, 0.2, 131)
    track = project_nodes_device(
        distances, np.array([470.0]), weights, modes)
    torch = pytest.importorskip("torch")
    torch.cuda.synchronize()
    actual = track.to_host()
    np.testing.assert_array_equal(actual[..., 0], -actual[..., 1])
    np.testing.assert_array_equal(actual.sum(axis=-1), 0.0)


def test_missing_cuda_runtime_has_clear_error(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(radiation_device, "_RUNTIME", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        project_nodes_device(*_inputs())
