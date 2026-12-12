"""Additive native bank readout over each impact's bounded local span."""
from __future__ import annotations

import numpy as np

from ...core.constants import SR
from ..native_buffer import float64_buffer_address
from ..windows import impact_span
from .pulse import _native_modes, _native_quad
from .readout import _listener_readout


def render_banks(renderer, prepared, audio, banks) -> None:
    """Add every selected bank directly into the caller-owned output."""
    for bank in banks:
        _render_bank(renderer, prepared, audio, bank)


def _render_bank(renderer, prepared, audio, bank) -> None:
    first, stop = impact_span(
        prepared.rows, bank, len(audio), prepared.pulses.shape[1],
        prepared.seating)
    if stop <= first:
        return
    real, imag, stride = _readout_gains(bank, first, stop)
    seating = _seating_window(prepared.seating, first, stop, len(audio))
    export = _bank_export(renderer)
    modes = _native_modes(bank)
    pickup = np.ascontiguousarray(
        bank.per_event_pickup_gains, dtype=np.float64)
    rc = export(
        modes, len(modes), _native_quad(bank),
        _pointer(real), _pointer(imag), stride, pickup,
        _local_rows(prepared.rows, first), len(prepared.rows),
        seating, SR, audio[first:stop],
        prepared.pulses, prepared.pulses.shape[1], stop - first)
    if rc:
        raise RuntimeError(f"Principled additive bank returned {rc}")


def _bank_export(renderer):
    export = getattr(
        renderer.sdt_so, "sdt_pbr_render_principled_bank_from_pulses", None)
    if export is None:
        raise RuntimeError("Prepared rendering requires the additive bank ABI")
    return export


def _readout_gains(bank, first, stop):
    track = _listener_readout(bank, first, stop)
    if track is None:
        return (np.ascontiguousarray(bank.radiation_gain.real),
                _native_quad(bank), 0)
    if track.ndim == 1:
        return (np.ascontiguousarray(track.real),
                np.ascontiguousarray(track.imag), 0)
    return (np.ascontiguousarray(track.real),
            np.ascontiguousarray(track.imag), stop - first)


def _local_rows(rows, first):
    local = np.array(rows, dtype=np.float64, copy=True)
    starts = np.floor(local[:, 0] * SR).astype(int)
    local[:, 0] = (starts - first) / SR
    rounded = np.floor(local[:, 0] * SR)
    below = rounded < starts - first
    local[below, 0] = np.nextafter(local[below, 0], np.inf)
    return local


def _seating_window(seating, first, stop, count):
    values = np.asarray(seating, dtype=np.float64)
    if values.shape != (count,):
        raise ValueError(
            "seating_decay length mismatch: "
            f"{values.shape}, expected {(count,)}")
    return np.ascontiguousarray(values[first:stop])


def _pointer(values):
    if values is None:
        return None
    return float64_buffer_address(values)
