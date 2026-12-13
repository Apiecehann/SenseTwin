"""Shared host windows for CPU and device friction readout.

The output span contains active drive plus one RT60. Propagation history is
computed separately and trimmed only for listener/device gain evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .windows import (
    bank_window, constant_source, geometry_span, listener_window,
    propagation_margin, render_span,
)

__all__ = [
    "HostWindow", "bank_window_span", "clip_window_span", "local_drive",
    "prepare_bank_window", "prepare_host_window", "window_for_span",
]


@dataclass(frozen=True)
class HostWindow:
    """One absolute output span and its retarded bank/listener context."""

    bank: object
    listener: object
    start: int
    stop: int
    first: int
    offset: int
    margin: int

    @property
    def count(self) -> int:
        return self.stop - self.start

    @property
    def trim(self) -> int:
        return self.start - self.first

    @property
    def geometry_count(self) -> int:
        return self.stop - self.first

    def drive(self, values: np.ndarray) -> np.ndarray:
        """Copy source-local forcing into the absolute output span."""
        return local_drive(values, self.offset, self.start, self.stop)

    def trim_gains(self, real, imag):
        """Remove propagation-only prefix samples from gain tracks."""
        trim = self.trim
        return (np.ascontiguousarray(real[:, trim:]),
                np.ascontiguousarray(imag[:, trim:]))

    def listener_context(self):
        """Materialize the listener over the shared geometry span."""
        return listener_window(self.listener, self.first, self.stop)


def local_drive(drive: np.ndarray, offset: int, start: int,
                stop: int) -> np.ndarray:
    """Copy source-local forcing into one absolute output span."""
    first = max(0, start - offset)
    last = min(drive.shape[1], stop - offset)
    values = np.zeros((drive.shape[0], stop - start), dtype=np.float64)
    if last > first:
        first_out = first - (start - offset)
        values[:, first_out:first_out + last - first] = drive[:, first:last]
    return values


def bank_window_span(bank, drive, offset: int, n_samples: int, *,
                     listener=None, span=None) -> tuple[int, int, int] | None:
    """Return output start/stop and the separate propagation margin."""
    start, stop = render_span(bank, drive, offset, n_samples)
    start, stop = clip_window_span(start, stop, span, n_samples)
    if stop <= start:
        return None
    return start, stop, _propagation_margin(bank, listener, n_samples)


def prepare_bank_window(bank, drive, offset: int, n_samples: int):
    """Prepare the listener-independent active+RT60 window for a bank."""
    return prepare_host_window(bank, drive, offset, n_samples, listener=None)


def prepare_host_window(bank, drive, offset: int, n_samples: int, *,
                        listener=None, span=None) -> HostWindow | None:
    """Prepare the shared bank/listener window used by every gain backend.

    ``offset`` is the absolute sample of source-local drive/pose sample zero.
    ``span`` optionally clips only the output span, never its pose history.
    """
    bounds = bank_window_span(
        bank, drive, offset, n_samples, listener=listener, span=span)
    if bounds is None:
        return None
    return window_for_span(bank, *bounds, offset, listener)


def window_for_span(bank, start: int, stop: int, margin: int, offset: int,
                    listener=None) -> HostWindow:
    """Build bank/listener context for an already selected output span."""
    first, _ = geometry_span(start, stop, margin, _listener_count(listener))
    return HostWindow(
        bank_window(bank, first, stop, offset), listener,
        start, stop, first, offset, margin)


def clip_window_span(start: int, stop: int, span, n_samples: int):
    """Clip an output span without changing its propagation history."""
    if span is None:
        return start, stop
    start = max(start, min(int(span[0]), n_samples))
    stop = min(stop, max(int(span[1]), start))
    return start, stop


def _propagation_margin(bank, listener, n_samples):
    if listener is None or _fixed_listener(listener, bank):
        return 0
    return propagation_margin(listener, bank, n_samples)


def _fixed_listener(listener, bank) -> bool:
    source = bank.radiation_source
    tracks = getattr(source, "poses", None)
    return (listener._static_positions and tracks is not None
            and constant_source(source))


def _listener_count(listener) -> int:
    return len(listener.positions) if listener is not None else 0
