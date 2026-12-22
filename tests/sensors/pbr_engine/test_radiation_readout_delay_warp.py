"""Causality and parity contracts for representative-delay readout."""
from __future__ import annotations

import subprocess
import sys
from contextlib import contextmanager

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics import (
    radiation_readout_delay_warp as delayed,
    radiation_readout_warp as immediate,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation_device import (
    DeviceGainTrack,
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


def _inputs(modes=131, samples=13, seed=41):
    rng = np.random.default_rng(seed)
    return tuple(rng.normal(size=(modes, samples)) for _ in range(4))


def _cuda(torch, values):
    return tuple(torch.as_tensor(value, dtype=torch.float64, device="cuda")
                 for value in values)


def _host(tensors):
    return tuple(value.cpu().numpy() for value in tensors)


def _sample(values, source):
    if source < 0:
        return 0.0
    left = int(np.floor(source))
    fraction = source - left
    right = min(left + 1, len(values) - 1)
    return values[left] + fraction * (values[right] - values[left])


def _column(width, sample):
    return 0 if width == 1 else sample


def _expected(values, delay):
    real, imag, velocity, accel = values
    output = np.zeros(velocity.shape[1])
    for mode in range(velocity.shape[0]):
        for sample in range(velocity.shape[1]):
            column = _column(delay.shape[1], sample)
            source = sample - delay[mode, column]
            gain_column = _column(real.shape[1], sample)
            output[sample] += real[mode, gain_column] * _sample(
                velocity[mode], source)
            output[sample] += imag[mode, gain_column] * _sample(
                accel[mode], source)
    return output


def _run(torch, values, delay):
    tensors = _cuda(torch, values)
    delay = torch.as_tensor(delay, dtype=torch.float64, device="cuda")
    return delayed.fused_modal_readout_delayed(
        tensors[:2], *tensors[2:], delay)


def _check(out, expected):
    actual = delayed.to_host(out)
    assert actual.shape == expected.shape and actual.dtype == np.float64
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-13)


def _track(torch, real, imag):
    return DeviceGainTrack(real=real, imag=imag, shape=real.shape,
                           device=real.device,
                           stream=torch.cuda.current_stream(real.device),
                           mode_kind="full")


def test_zero_delay_matches_existing_readout(cuda_runtime):
    torch, _ = cuda_runtime
    values = _inputs()
    tensors = _cuda(torch, values)
    zero = torch.zeros_like(tensors[2])
    old = immediate.fused_modal_readout(tensors[:2], *tensors[2:])
    new = delayed.fused_modal_readout_delayed(tensors[:2], *tensors[2:], zero)
    np.testing.assert_array_equal(delayed.to_host(new), immediate.to_host(old))


def test_integer_and_fractional_delay_parity(cuda_runtime):
    torch, _ = cuda_runtime
    values = _inputs(modes=7, samples=9)
    delay = np.array([[0.0, 1.0, 2.0, 0.5, 3.25, 20.0, 1.75, 4.0, 2.5]] * 7)
    _check(_run(torch, values, delay), _expected(values, delay))


def test_static_gain_and_static_delay(cuda_runtime):
    torch, _ = cuda_runtime
    values = _inputs(modes=65, samples=8)
    values = (values[0][:, :1], values[1][:, :1], *values[2:])
    delay = np.linspace(0.0, 2.5, 65)[:, None]
    tensors = _cuda(torch, values)
    out = delayed.fused_modal_readout_delayed(
        _track(torch, tensors[0], tensors[1]), *tensors[2:],
        _cuda(torch, (delay,))[0])
    _check(out, _expected(values, delay))


def test_dynamic_delay_uses_each_mode_and_sample(cuda_runtime):
    torch, _ = cuda_runtime
    values = _inputs(modes=130, samples=12)
    delay = np.arange(values[0].size, dtype=np.float64)
    delay = delay.reshape(values[0].shape)
    delay = (delay % 9) * 0.375
    _check(_run(torch, values, delay), _expected(values, delay))


def test_impulse_onset_is_strictly_zero_before_delay(cuda_runtime):
    torch, _ = cuda_runtime
    samples, onset, delay = 16, 6, 3
    velocity = np.zeros((1, samples))
    accel = np.zeros_like(velocity)
    velocity[0, onset] = 1.0
    accel[0, onset] = -2.0
    values = (np.ones_like(velocity), np.ones_like(velocity), velocity, accel)
    out = _run(torch, values, np.full((1, 1), delay, dtype=np.float64))
    actual = delayed.to_host(out)
    np.testing.assert_array_equal(actual[:onset + delay], 0.0)
    expected = np.zeros(samples)
    expected[onset + delay] = -1.0
    np.testing.assert_array_equal(actual, expected)


def test_fractional_impulse_has_bounded_preringing(cuda_runtime):
    torch, _ = cuda_runtime
    velocity = np.zeros((1, 12))
    velocity[0, 4] = 1.0
    values = (np.ones_like(velocity), np.zeros_like(velocity),
              velocity, velocity)
    delay = np.full((1, 1), 2.25)
    actual = delayed.to_host(_run(torch, values, delay))
    np.testing.assert_array_equal(actual[:6], 0.0)
    np.testing.assert_array_equal(actual[6:8], [0.75, 0.25])
    np.testing.assert_array_equal(actual[8:], 0.0)


def test_bitwise_determinism_across_mode_blocks(cuda_runtime):
    torch, _ = cuda_runtime
    values = _inputs()
    delay = np.full(values[0].shape, 1.75)
    first = _run(torch, values, delay)
    second = _run(torch, values, delay)
    assert delayed.to_host(first).tobytes() == (
        delayed.to_host(second).tobytes())


@contextmanager
def _forbid_sync(monkeypatch, torch, warp):
    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected transfer or global synchronization")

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
    values = _inputs(modes=129, samples=5)
    delay = np.full((129, 5), 0.5)
    stream = torch.cuda.current_stream()
    launches = []
    original = warp.launch

    def record(kernel, **kwargs):
        launches.append(kernel.key)
        return original(kernel, **kwargs)

    monkeypatch.setattr(warp, "launch", record)
    with _forbid_sync(monkeypatch, torch, warp):
        out = _run(torch, values, delay)
    assert launches == ["accumulate_mode_blocks", "reduce_mode_blocks"]
    assert torch.cuda.current_stream() == stream
    _check(out, _expected(values, delay))


def test_rejects_invalid_metadata_and_cpu_inputs(cuda_runtime):
    torch, _ = cuda_runtime
    real, imag, velocity, accel = _cuda(torch, _inputs())
    delay = torch.zeros_like(velocity)
    with pytest.raises(ValueError, match="FP64"):
        delayed.fused_modal_readout_delayed((real.float(), imag),
                                            velocity, accel, delay)
    with pytest.raises(ValueError, match="time dimension"):
        delayed.fused_modal_readout_delayed((real, imag), velocity, accel,
                                            delay[:, :2])
    with pytest.raises(ValueError, match="shapes must match"):
        delayed.fused_modal_readout_delayed((real, imag[:-1]),
                                            velocity, accel, delay)
    with pytest.raises(ValueError, match="CUDA tensor"):
        delayed.fused_modal_readout_delayed((real, imag), velocity, accel,
                                            delay.cpu())


def test_rejects_negative_delay_on_stream(cuda_runtime):
    code = """
import torch
from sensetwin.sensors.audio.pbr_engine.physics import (
    radiation_readout_delay_warp as delayed,
)
value = torch.ones((1, 2), dtype=torch.float64, device='cuda')
delay = torch.tensor([[0.0, -0.5]], dtype=torch.float64, device='cuda')
valid = delayed.fused_modal_readout_delayed(
    (value, value), value, value, torch.zeros_like(delay))
delayed.to_host(valid)
# CUDA may report the assertion on the next launch or at readback.
try:
    out = delayed.fused_modal_readout_delayed(
        (value, value), value, value, delay)
    delayed.to_host(out)
except RuntimeError as error:
    assert 'device-side assert' in str(error)
else:
    raise AssertionError('negative delay was accepted')
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True,
                            text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stderr


def test_missing_cuda_has_clear_error(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(delayed, "_RUNTIME", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="requires CUDA"):
        delayed.fused_modal_readout_delayed(None, None, None, None)
