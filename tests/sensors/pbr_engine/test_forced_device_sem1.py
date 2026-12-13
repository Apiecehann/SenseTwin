"""Nonzero representative delay is characterized, not called native parity."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from test_forced_device import _case, _cpu_delayed, _cpu_forced
from test_native_parity import native_lib  # noqa: F401
from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.render import forced_device as device
from sensetwin.sensors.audio.pbr_engine.render import friction_batch
from sensetwin.sensors.audio.pbr_engine.render.friction_windows import (
    prepare_host_window,
)
from sensetwin.sensors.audio.pbr_engine.render.listener import active_listener
from sensetwin.sensors.audio.pbr_engine.render.native_batch import NativeBatch


@pytest.fixture
def cuda_runtime():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    warp = pytest.importorskip("warp")
    if warp.get_cuda_device_count() < 1:
        pytest.skip("Warp has no CUDA device")
    return torch, warp


def test_nonzero_delay_matches_device_reference_not_native(cuda_runtime,
                                                           native_lib,
                                                           monkeypatch):
    torch, _ = cuda_runtime
    case = _case()
    delay_samples = 3.25
    real = case.bank.radiation_gain.real
    imag = case.bank.radiation_gain.imag

    def delayed_gain(_surface, _frequencies, _block, _scale, distance, _rate):
        count = distance.distances.shape[1]
        values = (real[:, None], imag[:, None],
                  np.full((2, 1), delay_samples))
        return tuple(torch.as_tensor(
            value, dtype=torch.float64, device="cuda").expand(2, count)
            for value in values)

    monkeypatch.setattr(device, "component_gain_device", delayed_gain)
    monkeypatch.setattr(
        friction_batch, "local_gains",
        lambda *_args: (real.copy(), imag.copy(), 0))
    token = active_listener.set(case.listener)
    try:
        actual, native = np.zeros(case.n), np.zeros(case.n)
        plans = [(case.bank, case.drive, case.offset)]
        friction_batch.render_banks(None, plans, actual, case.n, device=True)
        renderer = SimpleNamespace(native_batch=NativeBatch(native_lib))
        friction_batch.render_banks(renderer, plans, native, case.n)
        window = prepare_host_window(
            case.bank, case.drive, case.offset, case.n, listener=case.listener)
        forcing = window.drive(case.drive)
        velocity, accel = _cpu_forced(case.bank, forcing)
        count = window.count
        gains = (np.broadcast_to(real[:, None], (2, count)),
                 np.broadcast_to(imag[:, None], (2, count)),
                 np.full((2, count), delay_samples))
        reference = _cpu_delayed(gains[0], gains[1], velocity, accel, gains[2])
        expected = np.zeros(case.n)
        expected[window.start:window.stop] = reference
    finally:
        active_listener.reset(token)
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-14)
    difference = float(np.max(np.abs(actual - native)))
    assert difference > 1.0e-6


def test_device_commit_preserves_existing_audio_and_empty_plans(cuda_runtime,
                                                                monkeypatch):
    torch, _ = cuda_runtime
    case = _case()
    real = case.bank.radiation_gain.real
    imag = case.bank.radiation_gain.imag

    def zero_gain(_surface, _frequencies, _block, _scale, distance, _rate):
        count = distance.distances.shape[1]
        values = (real[:, None], imag[:, None], np.zeros((2, 1)))
        return tuple(torch.as_tensor(
            value, dtype=torch.float64, device="cuda").expand(2, count)
            for value in values)

    monkeypatch.setattr(device, "component_gain_device", zero_gain)
    token = active_listener.set(case.listener)
    try:
        audio = np.full(case.n, 7.0)
        device.render_banks_device([], audio, case.n)
        np.testing.assert_array_equal(audio, 7.0)
        device.render_banks_device(
            [(case.bank, case.drive, case.offset)], audio, case.n)
        assert np.max(np.abs(audio[64:72] - 7.0)) == 0.0
        assert np.max(np.abs(audio[72:160] - 7.0)) > 1.0e-6
    finally:
        active_listener.reset(token)
