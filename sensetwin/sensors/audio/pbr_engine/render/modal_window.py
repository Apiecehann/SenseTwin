"""Absolute observation windows for a fixed, prescribed modal drive."""

from dataclasses import dataclass
from math import ceil, isfinite
from operator import index

import numpy as np

from ..core.constants import SR
from ..core.numeric import numeric
from ..physics.bank import ModalBank
from ..physics.linear_response import ModalResponse, ModalState


@dataclass(frozen=True, eq=False)
class ModalCheckpoint:
    """Continuation including the last force change and waves in flight."""

    stop: int
    state: ModalState
    origin: ModalState
    force: tuple[float, ...] | None
    pending_pa: np.ndarray
    changes: int
    _owner: object


def _freeze(values):
    return np.frombuffer(values.tobytes(), dtype=np.float64)


def _load(force):
    if force is None:
        return None
    values = np.asarray(force, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("Expected a vector of port loads")
    return tuple(values.tolist())


def _read(bank, origin, generalized, times):
    if not len(times) or not len(origin.q):
        return np.zeros(len(times))
    inputs = np.concatenate((
        bank, origin.q, origin.v, generalized, times,
    ))
    return numeric(1103, [len(origin.q), origin.time_s], inputs, len(times))


class ModalWindow:
    """Single-owner receiver with fixed delay in fractional audio samples."""

    def __init__(self, bank: ModalBank, trace=None, *, delay_samples=0):
        delay = float(delay_samples)
        if not isfinite(delay) or delay < 0:
            raise ValueError("Expected a finite nonnegative delay")
        self._delay = delay
        self._flight = ceil(delay)
        self._model = ModalResponse(bank, trace)
        self._bank = np.concatenate((
            bank.frequency_hz, bank.rt60_s, bank.mass_kg,
            bank.gain_rad, bank.quadrature_gain,
        ))
        rest = self._model.rest()
        self._current = ModalCheckpoint(
            0, rest, rest, None, _freeze(np.zeros(self._flight)),
            0, object(),
        )

    def checkpoint(self) -> ModalCheckpoint:
        return self._current

    def restore(self, checkpoint: ModalCheckpoint):
        if checkpoint._owner is not self._current._owner:
            raise ValueError("Expected this receiver's checkpoint")
        self._current = checkpoint

    def _segment(self, origin, end, force, times, pressure):
        final = self._model.at(origin, end, force)
        pressure[:] = _read(
            self._bank, origin, final.generalized_force, times,
        )
        return final.state

    def _advance(self, opening, deadline, changes, times, pressure):
        origin, force = opening.origin, opening.force
        cursor, count = 0, opening.changes
        earliest = opening.stop / SR
        for when, load in changes:
            when = float(when)
            if not earliest <= when < deadline:
                raise ValueError("Change outside the uncommitted prefix")
            end = times.searchsorted(when)
            origin = self._segment(
                origin, when, force, times[cursor:end], pressure[cursor:end],
            )
            cursor, force = end, _load(load)
            earliest = np.nextafter(when, np.inf)
            count += 1
        state = self._segment(
            origin, deadline, force, times[cursor:], pressure[cursor:],
        )
        return state, origin, force, count

    def observe(self, start, stop, changes=()) -> np.ndarray:
        """Commit [start, stop) in Pa on the absolute 48 kHz sample grid.

        Supply strictly increasing (absolute seconds, new port force) pairs
        from the previous stop through the gap and window, excluding stop.
        A force persists until replaced. Use None to release all ports.
        """
        opening = self._current
        start, stop = index(start), index(stop)
        if not opening.stop <= start < stop:
            raise ValueError("Expected a new nonempty observation window")
        # Only new emissions arriving at or after start need evaluation.
        first = max(start, opening.stop + self._flight)
        arrivals = np.arange(first, stop + self._flight, dtype=np.float64)
        # A tiny positive delay must stay before the next force boundary.
        upper = (arrivals - self._flight + 1) / SR
        times = np.minimum(
            (arrivals - self._delay) / SR, np.nextafter(upper, -np.inf),
        )
        pressure = np.empty(stop - start + self._flight)
        pressure[:first-start] = opening.pending_pa[start-opening.stop:]
        state, origin, force, count = self._advance(
            opening, stop / SR, changes, times, pressure[first-start:],
        )
        size = stop - start
        result = pressure[:size]
        self._current = ModalCheckpoint(
            stop, state, origin, force, _freeze(pressure[size:]),
            count, opening._owner,
        )
        return result
