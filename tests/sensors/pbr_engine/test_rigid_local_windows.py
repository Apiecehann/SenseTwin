"""Rigid listener/radiation windows avoid full-clip temporaries."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.core.microphone import (
    MicrophoneFrame, MicrophonePose, MicrophoneSpec,
)
from sensetwin.sensors.audio.pbr_engine.render.listener import (
    _registered_sources, active_listener, build_listener_track,
)
from sensetwin.sensors.audio.pbr_engine.render.listener_geometry import (
    retarded_geometry,
)
from sensetwin.sensors.audio.pbr_engine.render.rigid import mixin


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


def _contact():
    return SimpleNamespace(
        measured_load=(0.02, 0.02, 2.0),
        law=SimpleNamespace(tau_c_s=0.001), position_m=POSITION,
        time_s=960.0 / SR)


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
