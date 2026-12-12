"""Rigid listener/radiation windows avoid full-clip temporaries."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.signal import fftconvolve

from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.core.microphone import (
    MicrophoneFrame, MicrophonePose, MicrophoneSpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.bank import ModalBank
from sensetwin.sensors.audio.pbr_engine.physics.loaded.kernels import (
    _reconstruct_residual_pulse,
)
from sensetwin.sensors.audio.pbr_engine.render.listener import (
    _registered_sources, active_listener, build_listener_track,
    listener_gain, listener_gain_track,
)
from sensetwin.sensors.audio.pbr_engine.render.listener_geometry import (
    retarded_geometry,
)
from sensetwin.sensors.audio.pbr_engine.render.rigid import mixin, readout


N = 48_000
POSITION = (0.0, 0.0, 0.0)


def _pose(x):
    return MicrophonePose((x, 0.0, 0.0))


def _context(moving=False):
    spec = MicrophoneSpec("mic", _pose(1.0))
    end = _pose(3.0 if moving else 1.0)
    frames = (MicrophoneFrame(0.0, (_pose(1.0),)),
              MicrophoneFrame(1.0, (end,)))
    return build_listener_track((spec,), frames, N, 1.0).contexts[0]


class _GainSource:
    def gain(self, receiver):
        return np.array([0.8 + 0.2j, -0.4 + 0.1j])

    def gain_track(self, receivers, receiver_at, sample_rate):
        x = receivers[:, 0]
        return np.stack((x + 0.2j, 2.0 * x - 0.1j))


def _bank():
    bank = ModalBank(
        np.array([300.0, 700.0]), np.array([0.02, 0.01]),
        np.array([0.1, 0.2]), np.array([1.0 + 0.5j, -0.3 + 0.2j]),
        np.array([[0.7, -0.2]]), ("a", "b"), np.array([0.01, 0.02]))
    object.__setattr__(bank, "radiation_source", _GainSource())
    return bank


def _contact():
    return SimpleNamespace(
        measured_load=(0.02, 0.02, 2.0),
        law=SimpleNamespace(tau_c_s=0.001), position_m=POSITION,
        time_s=960.0 / SR)


def _reference_driven(bank, contact, start):
    force = np.zeros(8)
    impulse, duration, peak = contact.measured_load
    residual = impulse - np.sum(force) / SR
    remaining = duration - contact.law.tau_c_s
    start += 48 + round(contact.law.tau_c_s * SR)
    drive = _reconstruct_residual_pulse(residual, remaining, peak, SR)
    tail = min(N - start, int(np.ceil(SR * max(bank.rt60_s))))
    track = listener_gain_track(bank, N)
    if not active_listener.get().moving:
        track = np.repeat(listener_gain(bank)[:, None], N, axis=1)
    response = np.zeros(tail)
    t = np.arange(tail) / SR
    for index, (rate, w) in enumerate(zip(
            np.log(1000.0) / bank.rt60_s,
            2.0 * np.pi * bank.frequency_hz)):
        gain = track[index, start:start + tail]
        pickup = bank.per_event_pickup_gains[0, index]
        mass = bank.mass_kg[index]
        real = gain.real * pickup / mass
        imag = gain.imag * pickup / mass
        ratio = rate / w
        cosine, sine = np.cos(w * t), np.sin(w * t)
        response += np.exp(-rate * t) * (
            real * (cosine - ratio * sine)
            + imag * (-2.0 * ratio * cosine
                      - (1.0 - ratio * ratio) * sine))
    result = np.zeros(N)
    value = fftconvolve(drive / SR, response)
    count = min(N - start, len(value))
    result[start:start + count] = value[:count]
    return result


@pytest.mark.parametrize("moving", [False, True])
def test_driven_load_uses_only_local_listener_gains(monkeypatch, moving):
    bank, contact = _bank(), _contact()
    calls = []
    original = readout.listener_gain_track

    def counted(*args, **kwargs):
        calls.append((args[1], len(kwargs["positions"]),
                      kwargs["context"].start_sample))
        return original(*args, **kwargs)

    monkeypatch.setattr(readout, "listener_gain_track", counted)
    listener = _context(moving)
    token = active_listener.set(listener)
    try:
        expected = _reference_driven(bank, contact, 960)
        actual = np.zeros(N)
        mixin.RigidMixin._driven_load(
            actual, 960, bank, 0, contact, np.zeros(8))
    finally:
        active_listener.reset(token)
    np.testing.assert_allclose(actual, expected, rtol=1.0e-13, atol=1.0e-15)
    if moving:
        start = 960 + 48 + round(contact.law.tau_c_s * SR)
        tail = int(np.ceil(SR * max(bank.rt60_s)))
        margin = readout.propagation_margin(listener, bank, start + tail)
        first = max(0, start - margin)
        assert calls == [(start + tail - first, start + tail - first, first)]
    else:
        assert calls == []
        token = active_listener.set(_context())
        try:
            assert mixin._listener_readout(bank, 10, 20).shape == (2,)
        finally:
            active_listener.reset(token)


def _source():
    return np.array([0.25, -0.5, 1.0, 0.0, -0.75, 0.125,
                     0.5, -0.25, 0.0, 0.75, -1.0, 0.375, 0.625])


def _reference_radiation(source, contact, start, listener):
    track = np.zeros(N)
    size = min(len(source), N - start)
    track[start:start + size] = source[:size]
    distance, retarded = retarded_geometry(
        contact.position_m, listener, N)
    return np.interp(retarded, np.arange(N), track,
                     left=0.0, right=0.0) / distance


@pytest.mark.parametrize("moving", [False, True])
@pytest.mark.parametrize("start", [0, 960, N - 5])
def test_radiation_is_local_and_matches_full_reference(
        monkeypatch, moving, start):
    source, contact = _source(), _contact()
    listener = _context(moving)
    calls = []
    original = mixin.retarded_geometry

    def counted(*args, **kwargs):
        span = args[3]
        calls.append((args[2], span[1] - span[0]))
        return original(*args, **kwargs)

    monkeypatch.setattr(mixin, "retarded_geometry", counted)
    sources_token = _registered_sources.set(())
    token = active_listener.set(listener)
    try:
        expected = _reference_radiation(source, contact, start, listener)
        actual = np.zeros(N)
        mixin.RigidMixin._add_radiation(actual, source, contact, start)
        registered = _registered_sources.get()
        assert len(registered) == 1
        assert registered[0][1] is None
        np.testing.assert_array_equal(registered[0][0], POSITION)
    finally:
        active_listener.reset(token)
        _registered_sources.reset(sources_token)
    np.testing.assert_allclose(actual, expected, rtol=1.0e-12, atol=1.0e-14)
    assert len(calls) == 1
    assert calls[0][0] == N
    assert 0 < calls[0][1] < 1_000


def test_unknown_radiation_bound_uses_full_remaining_clip(monkeypatch):
    source = _source()
    contact = SimpleNamespace(position_m=np.zeros((N, 3)))
    calls = []
    original = mixin.retarded_geometry

    def counted(*args, **kwargs):
        span = args[3]
        calls.append(span[1] - span[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(mixin, "retarded_geometry", counted)
    sources_token = _registered_sources.set(())
    token = active_listener.set(_context(moving=True))
    try:
        actual = np.zeros(N)
        mixin.RigidMixin._add_radiation(actual, source, contact, 960)
    finally:
        active_listener.reset(token)
        _registered_sources.reset(sources_token)
    assert calls == [N - 960]


@pytest.mark.parametrize("start", [960, N - 5])
def test_no_listener_radiation_keeps_reference_addition(start):
    source, contact = _source(), _contact()
    expected = np.zeros(N)
    size = min(len(source), N - start)
    expected[start:start + size] += source[:size]
    actual = np.zeros(N)
    token = active_listener.set(None)
    try:
        mixin.RigidMixin._add_radiation(actual, source, contact, start)
    finally:
        active_listener.reset(token)
    np.testing.assert_array_equal(actual, expected)


def test_radiation_event_preserves_timed_and_untimed_registration():
    contact, source = _contact(), _source()
    event = SimpleNamespace(contact=contact, event_index=0, force=None,
                            sources=(source,))
    renderer = SimpleNamespace(_add_radiation=mixin.RigidMixin._add_radiation)
    plan = SimpleNamespace(punch_mass_kg=1.0)
    sources_token = _registered_sources.set(())
    token = active_listener.set(_context())
    try:
        mixin._apply_radiation_event(
            renderer, np.zeros(N), plan, event)
        registered = _registered_sources.get()
    finally:
        active_listener.reset(token)
        _registered_sources.reset(sources_token)
    assert len(registered) == 2
    assert registered[0][1] == contact.time_s
    assert registered[1][1] is None
    np.testing.assert_array_equal(registered[0][0], POSITION)
    np.testing.assert_array_equal(registered[1][0], POSITION)
