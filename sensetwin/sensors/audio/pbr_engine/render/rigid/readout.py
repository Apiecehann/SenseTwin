"""Local modal listener readouts with conservative retarded history."""
from __future__ import annotations

import numpy as np

from ..listener import active_listener, listener_gain, listener_gain_track
from ..windows import (
    bank_window, constant_source, geometry_span, propagation_margin,
)


def _listener_readout(bank, start: int, stop: int):
    listener = active_listener.get()
    if listener is None:
        return None
    if _fixed_readout(bank, listener):
        return np.asarray(listener_gain(bank), dtype=complex)
    return _moving_readout(bank, listener, start, stop)


def _fixed_readout(bank, listener) -> bool:
    if not listener._static_positions:
        return False
    source = getattr(bank, "radiation_source", None)
    poses = getattr(source, "poses", None)
    return poses is None or constant_source(source)


def _moving_readout(bank, listener, start, stop):
    margin = propagation_margin(listener, bank, stop)
    first, _ = geometry_span(start, stop, margin, stop)
    context = listener.window(first, stop)
    local = bank_window(bank, first, stop, 0)
    positions = context.positions
    if len(positions) == 1:
        positions = np.broadcast_to(positions[0], (stop - first, 3))
    gains = listener_gain_track(
        local, stop - first, positions=positions, context=context)
    offset = start - first
    return gains[:, offset:offset + stop - start]
