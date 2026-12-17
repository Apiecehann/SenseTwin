"""Empty modal banks keep a fixed empty native gain layout."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from sensetwin.sensors.audio.pbr_engine.render.friction_gains import (
    local_gains, prepare_window_gains,
)
from sensetwin.sensors.audio.pbr_engine.render.listener import active_listener
from sensetwin.sensors.audio.pbr_engine.render.friction_batch import _windows
from test_friction_render import _bank, _listener


def test_empty_bank_uses_fixed_empty_gains_for_moving_listener():
    bank = replace(
        _bank(), frequency_hz=np.zeros(0), rt60_s=np.zeros(0),
        mass_kg=np.zeros(0), radiation_gain=np.zeros(0, dtype=complex),
        per_event_pickup_gains=np.zeros((1, 0)), labels=(),
        loss_eta=np.zeros(0), radiation_resistance=np.zeros(0))
    token = active_listener.set(_listener(10))
    try:
        for request in (prepare_window_gains(bank, 2, 8, 0, 2),
                        local_gains(bank, 2, 8, 0, 2)):
            assert request[0].shape == request[1].shape == (0,)
            assert request[2] == 0
    finally:
        active_listener.reset(token)


def test_empty_bank_does_not_create_span_only_native_job():
    bank = _bank()
    empty = replace(
        bank, frequency_hz=np.zeros(0), rt60_s=np.zeros(0),
        mass_kg=np.zeros(0), radiation_gain=np.zeros(0, dtype=complex),
        per_event_pickup_gains=np.zeros((1, 0)), labels=(),
        loss_eta=np.zeros(0), radiation_resistance=np.zeros(0))
    assert _windows(((empty, np.zeros((0, 4)), 0, None),), 4) == []
