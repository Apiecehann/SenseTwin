"""Serial listener-gain materialization for friction and impact banks."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .listener import active_listener, listener_gain, listener_gain_track
from .windows import (
    bank_window, constant_source, geometry_span, listener_window,
)


def local_gains(bank, start, stop, offset, margin: int = 0):
    """Output gains with at most Dmax/c earlier retarded pose history."""
    listener = active_listener.get()
    if listener is None:
        real = np.ascontiguousarray(bank.radiation_gain.real)
        return real, np.ascontiguousarray(bank.radiation_gain.imag), 0
    if fixed_listener_source(bank):
        gains = listener_gain(bank)
        return (np.ascontiguousarray(gains.real),
                np.ascontiguousarray(gains.imag), 0)
    first, _ = geometry_span(start, stop, margin, len(listener.positions))
    local = bank_window(bank, first, stop, offset)
    context = listener_window(listener, first, stop)
    gains = listener_gain_track(local, stop - first, context=context)
    trim = start - first
    real = np.ascontiguousarray(gains.real[:, trim:])
    imag = np.ascontiguousarray(gains.imag[:, trim:])
    return real, imag, stop - start


def fixed_listener_source(bank) -> bool:
    listener = active_listener.get()
    source = bank.radiation_source
    tracks = getattr(source, "poses", None)
    return (listener is not None and listener._static_positions
            and tracks is not None and constant_source(source))


def static_listener(listener) -> bool:
    positions = listener.positions
    return len(positions) <= 1 or np.allclose(positions, positions[0])


def expanded_bank(bank, n: int, offset: int = 0):
    source = bank.radiation_source
    if not hasattr(source, "poses"):
        return bank
    indices = np.clip(np.arange(n) - offset, 0, len(source.poses[0]) - 1)
    poses = tuple(track[indices] for track in source.poses)
    return replace(bank, radiation_source=replace(source, poses=poses))


def full_gains(bank, n: int, offset: int = 0):
    if fixed_listener_source(bank):
        return fixed_gains(bank, n, (0, n))
    local = expanded_bank(bank, n, offset)
    gains = listener_gain_track(local, n)
    return (np.ascontiguousarray(gains.real),
            np.ascontiguousarray(gains.imag), n)


def window_gains(bank, n: int, span, offset: int):
    listener = active_listener.get()
    if not static_listener(listener) or not hasattr(
            bank.radiation_source, "poses"):
        return full_gains(bank, n, offset)
    if fixed_listener_source(bank):
        return fixed_gains(bank, n, span)
    start, stop = span
    first, last = start - offset, stop - offset
    poses = tuple(track[first:last]
                  for track in bank.radiation_source.poses)
    source = replace(bank.radiation_source, poses=poses)
    local = replace(bank, radiation_source=source)
    gains = listener_gain_track(
        local, stop - start, listener.positions[start:stop])
    full = np.zeros((len(bank.frequency_hz), n), dtype=complex)
    full[:, start:stop] = gains
    return (np.ascontiguousarray(full.real),
            np.ascontiguousarray(full.imag), n)


def fixed_gains(bank, n: int, span):
    gains = listener_gain(bank)
    full = np.zeros((len(bank.frequency_hz), n), dtype=complex)
    start, stop = span
    full[:, start:stop] = gains[:, None]
    return (np.ascontiguousarray(full.real),
            np.ascontiguousarray(full.imag), n)
