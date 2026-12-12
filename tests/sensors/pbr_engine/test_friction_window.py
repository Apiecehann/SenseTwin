"""Static-listener friction gains can skip inactive source intervals."""
from dataclasses import replace

import numpy as np

from test_friction_render import (
    N, _listener, _observation, _prepare, _renderer, _source, native_lib,
)
from sensetwin.sensors.audio.pbr_engine.render.friction import _readout_gains
from sensetwin.sensors.audio.pbr_engine.render.listener import active_listener


def test_windowed_static_listener_gains_match_full_track(native_lib):
    source = replace(
        _source(local=True), start_s=0.02, end_s=0.06,
        sample_times_s=(0.02, 0.04))
    renderer = _renderer(native_lib)
    prepared = _prepare(renderer, _observation((source,)))
    bank = prepared.sources[0].banks[1].bank
    token = active_listener.set(_listener())
    try:
        full = _readout_gains(bank, N)
        window = _readout_gains(bank, N, (int(.02 * 48000), int(.06 * 48000)))
    finally:
        active_listener.reset(token)
    start, stop = int(.02 * 48000), int(.06 * 48000)
    np.testing.assert_allclose(window[0][:, start:stop], full[0][:, start:stop])
    np.testing.assert_allclose(window[1][:, start:stop], full[1][:, start:stop])
    assert not np.any(window[0][:, :start])
    assert not np.any(window[0][:, stop:])
