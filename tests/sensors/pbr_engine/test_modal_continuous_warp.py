"""Small-data contracts for independent continuous modal CUDA channels."""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics import (
    modal_continuous_warp as continuous,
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


def _cuda(torch, values):
    return tuple(torch.as_tensor(value, dtype=torch.float64, device="cuda")
                 for value in values)


def _reference(modes, drive, sample_rate):
    """Independent scalar-Python complex recurrence reference."""
    velocity = np.zeros_like(drive)
    accel = np.zeros_like(drive)
    for mode, (hz, rt60, _, _) in enumerate(modes):
        omega = 2.0 * np.pi * hz
        gamma = np.log(1000.0) / rt60
        angle = omega / sample_rate
        radius = np.exp(-gamma / sample_rate)
        pole = radius * np.exp(1j * angle)
        damping = gamma / omega
        state = 0.0j
        for sample, value in enumerate(drive[mode]):
            state = pole * state + value
            velocity[mode, sample] = state.real - damping * state.imag
            accel[mode, sample] = (-2.0 * damping * state.real
                                   - (1.0 - damping ** 2) * state.imag)
    return velocity, accel


def _finish(out, expected):
    torch = pytest.importorskip("torch")
    assert isinstance(out, tuple) and len(out) == 2
    for actual, reference in zip(out, expected):
        assert isinstance(actual, torch.Tensor)
        assert actual.is_cuda and actual.dtype == torch.float64
        assert actual.shape == reference.shape
    actual = continuous.to_host(out)
    for value, reference in zip(actual, expected):
        assert value.dtype == np.float64
        np.testing.assert_allclose(value, reference, rtol=2e-13, atol=2e-13)
    return actual


def _inputs(modes=7, samples=19):
    rng = np.random.default_rng(20261213)
    rows = np.empty((modes, 4), dtype=np.float64)
    rows[:, 0] = np.linspace(37.0, 311.0, modes)
    rows[:, 1] = np.linspace(0.09, 0.8, modes)
    rows[:, 2] = np.linspace(0.5, 3.0, modes)
    rows[:, 3] = np.linspace(-1.5, 2.0, modes)
    return rows, rng.normal(size=(modes, samples))


def _run(torch, values, sample_rate=48000.0):
    modes, drive = _cuda(torch, values)
    return continuous.continuous_channels_device(modes, drive, sample_rate)


def test_random_parity_and_optional_quad(cuda_runtime):
    torch, _ = cuda_runtime
    values = _inputs()
    modes, drive = _cuda(torch, values)
    out = continuous.continuous_channels_device(modes, drive, 48000.0, None)
    _finish(out, _reference(*values, 48000.0))


def test_free_decay_matches_reference(cuda_runtime):
    torch, _ = cuda_runtime
    modes, _ = _inputs(modes=3, samples=1)
    drive = np.zeros((3, 129))
    drive[:, 0] = (1.0, -0.25, 0.75)
    out = _run(torch, (modes, drive))
    _finish(out, _reference(modes, drive, 48000.0))


def test_zero_drive_is_zero(cuda_runtime):
    torch, _ = cuda_runtime
    values = _inputs()
    values = (values[0], np.zeros_like(values[1]))
    actual = _finish(_run(torch, values), _reference(*values, 48000.0))
    for channel in actual:
        np.testing.assert_array_equal(channel, 0.0)


@pytest.mark.parametrize("damping", [1.0, 2.0])
def test_critical_and_high_damping(cuda_runtime, damping):
    torch, _ = cuda_runtime
    modes, drive = _inputs(modes=2, samples=31)
    omega = 2.0 * np.pi * modes[:, 0]
    modes[:, 1] = np.log(1000.0) / (damping * omega)
    _finish(_run(torch, (modes, drive)),
            _reference(modes, drive, 48000.0))


def test_repeated_calls_are_bitwise_deterministic(cuda_runtime):
    torch, _ = cuda_runtime
    values = _inputs()
    first = continuous.to_host(_run(torch, values))
    second = continuous.to_host(_run(torch, values))
    for left, right in zip(first, second):
        assert left.tobytes() == right.tobytes()


@contextmanager
def _forbid_transfer_or_global_sync(monkeypatch, torch, warp):
    def forbidden(*args, **kwargs):
        raise AssertionError("channels transferred or globally synchronized")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "cpu", forbidden)
        patch.setattr(torch.Tensor, "numpy", forbidden)
        patch.setattr(torch.cuda, "synchronize", forbidden)
        patch.setattr(warp, "synchronize", forbidden)
        patch.setattr(warp, "synchronize_stream", forbidden)
        patch.setattr(warp, "synchronize_device", forbidden)
        yield


def test_no_d2h_global_sync_and_current_stream(cuda_runtime, monkeypatch):
    torch, warp = cuda_runtime
    modes, drive = _cuda(torch, _inputs())
    stream = torch.cuda.current_stream()
    launches = []
    original = warp.launch

    def record(kernel, **kwargs):
        launches.append((kernel.key, kwargs["dim"]))
        current = warp.get_stream("cuda:0")
        expected = warp.stream_from_torch(stream)
        assert current.cuda_stream == expected.cuda_stream
        return original(kernel, **kwargs)

    with _forbid_transfer_or_global_sync(monkeypatch, torch, warp):
        monkeypatch.setattr(warp, "launch", record)
        out = continuous.continuous_channels_device(modes, drive, 48000.0)
    assert launches == [("continuous_channels", modes.shape[0])]
    assert torch.cuda.current_stream() == stream
    _finish(out, _reference(*_inputs(), 48000.0))


def test_noncontiguous_inputs(cuda_runtime):
    torch, _ = cuda_runtime
    modes, drive = _cuda(torch, _inputs())
    out = continuous.continuous_channels_device(
        modes.t().contiguous().t(), drive.t().contiguous().t(), 48000.0)
    _finish(out, _reference(*_inputs(), 48000.0))


def test_rejects_invalid_mode_shape(cuda_runtime):
    torch, _ = cuda_runtime
    modes, drive = _cuda(torch, _inputs())
    with pytest.raises(ValueError, match="shape"):
        continuous.continuous_channels_device(modes[:, :3], drive, 48000.0)


def test_rejects_mismatched_mode_count(cuda_runtime):
    torch, _ = cuda_runtime
    modes, drive = _cuda(torch, _inputs())
    with pytest.raises(ValueError, match="mode counts"):
        continuous.continuous_channels_device(modes, drive[:1], 48000.0)


def test_rejects_non_fp64_inputs(cuda_runtime):
    torch, _ = cuda_runtime
    modes, drive = _cuda(torch, _inputs())
    with pytest.raises(ValueError, match="FP64"):
        continuous.continuous_channels_device(modes.float(), drive, 48000.0)


def test_rejects_cpu_inputs(cuda_runtime):
    torch, _ = cuda_runtime
    modes, drive = _cuda(torch, _inputs())
    with pytest.raises(ValueError, match="CUDA tensor"):
        continuous.continuous_channels_device(modes.cpu(), drive, 48000.0)


def test_rejects_invalid_sample_rate(cuda_runtime):
    torch, _ = cuda_runtime
    modes, drive = _cuda(torch, _inputs())
    with pytest.raises(ValueError, match="sample_rate"):
        continuous.continuous_channels_device(modes, drive, float("nan"))


def test_rejects_quad_because_gain_is_unused(cuda_runtime):
    torch, _ = cuda_runtime
    modes, drive = _cuda(torch, _inputs())
    with pytest.raises(ValueError, match="quad is unused"):
        continuous.continuous_channels_device(modes, drive, 48000.0, drive)


def test_missing_cuda_runtime_has_clear_error(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(continuous, "_RUNTIME", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="require CUDA"):
        continuous.continuous_channels_device(None, None, 48000.0)
