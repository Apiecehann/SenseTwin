"""Native-oracle parity for the independent CUDA contact pulse primitive."""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pytest

from job_adapter import run_job
from sensetwin.sensors.audio.pbr_engine.physics.impact import (
    contact_pulse_warp as pulse,
)
from sensetwin.sensors.audio.pbr_engine.render.native_batch import PbrJobKind
from test_native_parity import native_lib  # noqa: F401


@pytest.fixture
def cuda_runtime():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    warp = pytest.importorskip("warp")
    if warp.get_cuda_device_count() < 1:
        pytest.skip("Warp has no CUDA device")
    return torch, warp


def _tau(row):
    _, velocity, mass, stiffness, _, _ = row
    return 2.87 * ((mass * mass) / (0.5625 * stiffness**2 * velocity))**0.2


CASES = [
    ("typical", [0.005, 0.5, 0.1, 1.0e6, 0.0, 1.0e-4], 1024),
    ("short_os16", [0.005, 0.5, 0.1, 1.0e11, 0.0, 1.0e-4], 512),
    ("long_os8", [0.002, 0.5, 3.0, 1.0e4, 0.0, 0.1], 8192),
    ("subsample_os8", [0.000013, 0.5, 0.1, 1.0e6, 0.0, 1.0e-4], 1024),
    ("subsample_os16", [0.000003, 0.5, 0.1, 1.0e11, 0.0, 1.0e-4], 512),
    ("strong_release", [0.000013, 0.8, 0.2, 4.0e5, 5.0, 1.0e-3], 2048),
]


def _native(lib, rows, stride):
    force = np.zeros((len(rows), stride), dtype=np.float64)
    derivative = np.zeros_like(force)
    code = run_job(
        lib, PbrJobKind.PREPARE_IMPACT_PULSES, sample_rate=48000.0,
        events=np.ascontiguousarray(rows, dtype=np.float64),
        n_events=len(rows), out_pulses=force, out_derivatives=derivative,
        pulse_stride=stride, n_samples=48000)
    return code, force, derivative


def _host(result):
    return tuple(value.detach().cpu().numpy() for value in result)


def _errors(actual, expected):
    difference = np.abs(actual - expected)
    scale = max(float(np.max(np.abs(expected))), 1.0e-300)
    return float(np.max(difference)), float(np.max(difference) / scale)


def _assert_close(actual, expected):
    scale = max(float(np.max(np.abs(expected))), 1.0e-300)
    np.testing.assert_allclose(actual, expected, rtol=2.0e-12,
                               atol=2.0e-12 * scale)


def _expected_os(row):
    return 16 if _tau(row) < 8.0e-5 else 8


@pytest.mark.parametrize("name,row,stride", CASES, ids=[c[0] for c in CASES])
def test_native_prepared_parity(cuda_runtime, native_lib, name, row, stride):
    torch, _ = cuda_runtime
    rows = np.array([row], dtype=np.float64)
    expected_os = _expected_os(row)
    assert expected_os == (16 if name.endswith("os16") else 8)
    code, force, derivative = _native(native_lib, rows, stride)
    assert code == 0
    result = pulse.contact_pulse_device(
        torch.as_tensor(rows, dtype=torch.float64, device="cuda"),
        stride, 48000.0)
    actual_force, actual_derivative, counts, valid = _host(result)
    expected_count = int(np.flatnonzero(force[0])[-1]) + 1
    assert valid.tolist() == [True]
    assert counts.tolist() == [expected_count]
    assert expected_count < stride
    assert np.all(actual_force[0, expected_count:] == 0.0)
    assert np.all(actual_derivative[0, expected_count:] == 0.0)
    force_errors = _errors(actual_force, force)
    derivative_errors = _errors(actual_derivative, derivative)
    print(f"{name}: count={expected_count} os={expected_os} "
          f"force max_abs={force_errors[0]:.3e} "
          f"max_rel={force_errors[1]:.3e} "
          f"derivative max_abs={derivative_errors[0]:.3e} "
          f"max_rel={derivative_errors[1]:.3e}")
    _assert_close(actual_force, force)
    _assert_close(actual_derivative, derivative)


def test_multi_event_invalid_isolation(cuda_runtime, native_lib):
    torch, _ = cuda_runtime
    rows = np.array([CASES[0][1], CASES[1][1], CASES[-1][1]],
                    dtype=np.float64)
    invalid = rows.copy()
    invalid[1, 1] = np.nan
    code, force, derivative = _native(native_lib, rows[[0, 2]], 1024)
    assert code == 0
    result = pulse.contact_pulse_device(
        torch.as_tensor(invalid, dtype=torch.float64, device="cuda"),
        1024, 48000.0)
    actual_force, actual_derivative, counts, valid = _host(result)
    assert valid.tolist() == [True, False, True]
    assert counts[1] == 0
    assert np.all(actual_force[1] == 0.0)
    assert np.all(actual_derivative[1] == 0.0)
    for index, source in ((0, 0), (2, 1)):
        np.testing.assert_allclose(actual_force[index], force[source],
                                   rtol=2.0e-12, atol=1.0e-12)
        np.testing.assert_allclose(actual_derivative[index],
                                   derivative[source], rtol=2.0e-12,
                                   atol=1.0e-8)


@pytest.mark.parametrize("column,value", [
    (0, np.inf), (0, -1.0), (0, np.nan), (1, 0.0), (2, -1.0),
    (3, np.nan), (4, -0.1),
])
def test_invalid_numerical_events(cuda_runtime, column, value):
    torch, _ = cuda_runtime
    row = np.array(CASES[0][1], dtype=np.float64)
    row[column] = value
    result = pulse.contact_pulse_device(
        torch.as_tensor(np.array([row]), dtype=torch.float64, device="cuda"),
        1024, 48000.0)
    force, derivative, counts, valid = _host(result)
    assert not valid[0] and counts[0] == 0
    assert np.all(force == 0.0) and np.all(derivative == 0.0)


def test_insufficient_capacity_is_invalid(cuda_runtime, native_lib):
    torch, _ = cuda_runtime
    rows = np.array([CASES[0][1]], dtype=np.float64)
    code, _, _ = _native(native_lib, rows, 64)
    assert code != 0
    result = pulse.contact_pulse_device(
        torch.as_tensor(rows, dtype=torch.float64, device="cuda"), 64, 48000.0)
    force, derivative, counts, valid = _host(result)
    assert not valid[0] and counts[0] == 0
    assert np.all(force == 0.0) and np.all(derivative == 0.0)


def test_zero_events(cuda_runtime):
    torch, _ = cuda_runtime
    rows = torch.empty((0, 6), dtype=torch.float64, device="cuda")
    result = pulse.contact_pulse_device(rows, 512, 48000.0)
    assert result.force.shape == result.derivative.shape == (0, 512)
    assert result.counts.shape == result.valid.shape == (0,)
    assert result.counts.dtype == torch.int32
    assert result.valid.dtype == torch.bool


@pytest.mark.parametrize("case", ["dtype", "device", "shape", "stride"])
def test_rejects_bad_host_metadata(cuda_runtime, case):
    torch, _ = cuda_runtime
    rows = torch.tensor([CASES[0][1]], dtype=torch.float64, device="cuda")
    stride = 512
    cases = {"dtype": (rows.float(), stride),
             "device": (rows.cpu(), stride),
             "shape": (rows[:, :5], stride),
             "stride": (rows, 0)}
    rows, stride = cases[case]
    with pytest.raises(ValueError):
        pulse.contact_pulse_device(rows, stride, 48000.0)


def test_noncontiguous_rows(cuda_runtime, native_lib):
    torch, _ = cuda_runtime
    rows = np.array([CASES[0][1]], dtype=np.float64)
    code, force, derivative = _native(native_lib, rows, 1024)
    assert code == 0
    storage = torch.as_tensor(np.repeat(rows, 2, axis=1),
                              dtype=torch.float64, device="cuda")
    result = pulse.contact_pulse_device(storage[:, ::2], 1024, 48000.0)
    actual_force, actual_derivative, _, _ = _host(result)
    np.testing.assert_allclose(actual_force, force, rtol=2.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(actual_derivative, derivative, rtol=2.0e-12,
                               atol=1.0e-8)


@contextmanager
def _forbid_transfer(monkeypatch, torch, warp):
    def forbidden(*args, **kwargs):
        raise AssertionError("device primitive transferred or synchronized")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "cpu", forbidden)
        patch.setattr(torch.Tensor, "numpy", forbidden)
        patch.setattr(torch.Tensor, "item", forbidden)
        patch.setattr(torch.cuda, "synchronize", forbidden)
        patch.setattr(warp, "synchronize", forbidden)
        patch.setattr(warp, "synchronize_stream", forbidden)
        patch.setattr(warp, "synchronize_device", forbidden)
        yield


def test_current_stream_without_transfer(cuda_runtime, monkeypatch):
    torch, warp = cuda_runtime
    rows = torch.tensor([CASES[0][1]], dtype=torch.float64, device="cuda")
    stream = torch.cuda.Stream(device=rows.device)
    launches = []
    original = warp.launch

    def record(kernel, **kwargs):
        current = warp.get_stream(f"cuda:{rows.device.index}")
        expected = warp.stream_from_torch(stream)
        assert current.cuda_stream == expected.cuda_stream
        launches.append((kernel.key, kwargs["dim"]))
        return original(kernel, **kwargs)

    with torch.cuda.stream(stream):
        with _forbid_transfer(monkeypatch, torch, warp):
            monkeypatch.setattr(warp, "launch", record)
            pulse.contact_pulse_device(rows, 1024, 48000.0)
        assert torch.cuda.current_stream(rows.device) == stream
    assert launches == [("integrate_events", 1), ("decimate_events", 1)]


def test_first_fir_upload_on_current_stream(cuda_runtime, native_lib,
                                             monkeypatch):
    torch, warp = cuda_runtime
    rows = np.array([CASES[0][1]], dtype=np.float64)
    code, force, derivative = _native(native_lib, rows, 1024)
    assert code == 0
    gpu_rows = torch.as_tensor(rows, dtype=torch.float64, device="cuda")
    stream = torch.cuda.Stream(device=gpu_rows.device)
    expected_stream = warp.stream_from_torch(stream)
    stream.wait_stream(torch.cuda.current_stream(gpu_rows.device))
    saved_cache = pulse._FIR_CACHE.copy()
    pulse._FIR_CACHE.clear()
    uploads = []
    original_arrays = pulse._fir_arrays

    def upload(runtime, device):
        current = warp.get_stream(f"cuda:{gpu_rows.device.index}")
        assert current.cuda_stream == expected_stream.cuda_stream
        uploads.append(device)
        return original_arrays(runtime, device)

    try:
        with torch.cuda.stream(stream):
            with _forbid_transfer(monkeypatch, torch, warp):
                monkeypatch.setattr(pulse, "_fir_arrays", upload)
                result = pulse.contact_pulse_device(gpu_rows, 1024, 48000.0)
            actual_force, actual_derivative, counts, valid = _host(result)
            assert torch.cuda.current_stream(gpu_rows.device) == stream
        expected_count = int(np.flatnonzero(force[0])[-1]) + 1
        assert uploads == ["cuda:0"]
        assert len(pulse._FIR_CACHE) == 1
        assert valid.tolist() == [True]
        assert counts.tolist() == [expected_count]
        _assert_close(actual_force, force)
        _assert_close(actual_derivative, derivative)
    finally:
        pulse._FIR_CACHE.clear()
        pulse._FIR_CACHE.update(saved_cache)
