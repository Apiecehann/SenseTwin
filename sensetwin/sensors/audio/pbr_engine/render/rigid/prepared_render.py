"""Additive native bank readout over each impact's bounded local span."""
from __future__ import annotations

import numpy as np

from ...core.constants import SR
from ..windows import impact_span
from .batch import pulse_bank_job, run
from .readout import _listener_readout


def render_banks(renderer, prepared, audio, banks) -> None:
    """Materialize readouts serially, submit once and add in bank order."""
    windows = _windows(prepared, audio, banks)
    jobs = [_job(prepared, item) for item in windows]
    run(renderer, jobs, "Principled additive bank failed")
    for (_bank, first, stop), job in zip(windows, jobs):
        audio[first:stop] += job._audio_output[:stop - first]


def _windows(prepared, audio, banks):
    windows = []
    for bank in banks:
        first, stop = impact_span(
            prepared.rows, bank, len(audio), prepared.pulses.shape[1],
            prepared.seating)
        if stop > first:
            windows.append((bank, first, stop))
    return windows


def _job(prepared, window):
    bank, first, stop = window
    real, imag, stride = _readout_gains(bank, first, stop)
    seating = _seating_window(
        prepared.seating, first, stop, len(prepared.seating))
    return pulse_bank_job(
        bank, real, imag, stride, _local_rows(prepared.rows, first),
        seating, prepared.pulses, np.zeros(stop - first), stop - first)


def _readout_gains(bank, first, stop):
    track = _listener_readout(bank, first, stop)
    if track is None:
        from .pulse import _bank_readout_gains

        return _bank_readout_gains(bank, stop - first)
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
