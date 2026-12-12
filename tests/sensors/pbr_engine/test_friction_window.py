"""Static-listener friction gains can skip inactive source intervals."""
from dataclasses import replace

import numpy as np

from test_friction_render import (
    N, _listener, _observation, _prepare, _renderer, _source, native_lib,
)
from sensetwin.sensors.audio.pbr_engine.render import friction_gains
from sensetwin.sensors.audio.pbr_engine.render.friction import _readout_gains
from sensetwin.sensors.audio.pbr_engine.render.listener import active_listener


def test_windowed_static_listener_gains_match_full_track(native_lib):
    source = replace(
        _source(local=True), start_s=0.02, end_s=0.06,
        sample_times_s=(0.02, 0.04))
    renderer = _renderer(native_lib)
    prepared = _prepare(renderer, _observation((source,)))
    item = prepared.sources[0]
    bank = item.banks[1].bank
    token = active_listener.set(_listener())
    try:
        full = _readout_gains(bank, N, offset=item.start)
        window = _readout_gains(
            bank, N, (int(.02 * 48000), int(.06 * 48000)), item.start)
    finally:
        active_listener.reset(token)
    start, stop = int(.02 * 48000), int(.06 * 48000)
    np.testing.assert_allclose(window[0][:, start:stop], full[0][:, start:stop])
    np.testing.assert_allclose(window[1][:, start:stop], full[1][:, start:stop])
    assert not np.any(window[0][:, :start])
    assert not np.any(window[0][:, stop:])


def test_fixed_listener_and_poses_use_one_static_gain(native_lib, monkeypatch):
    source = _source(local=False)
    renderer = _renderer(native_lib)
    prepared = _prepare(renderer, _observation((source,)))
    bank = prepared.sources[0].banks[0].bank
    calls = []
    original = friction_gains.listener_gain

    def counted(value):
        result = original(value)
        calls.append(result)
        return result

    def forbidden(*args, **kwargs):
        raise AssertionError("fixed geometry must not build a gain track")

    monkeypatch.setattr(friction_gains, "listener_gain", counted)
    monkeypatch.setattr(friction_gains, "listener_gain_track", forbidden)
    token = active_listener.set(_listener())
    try:
        real, imag, stride = _readout_gains(bank, N, (0, 96))
    finally:
        active_listener.reset(token)
    assert len(calls) == 1
    assert stride == N
    expected_real = np.broadcast_to(calls[0].real[:, None], (1, 96))
    expected_imag = np.broadcast_to(calls[0].imag[:, None], (1, 96))
    np.testing.assert_allclose(real[:, :96], expected_real)
    np.testing.assert_allclose(imag[:, :96], expected_imag)
    assert not np.any(real[:, 96:])
    assert not np.any(imag[:, 96:])
