"""Timed snapshots of a fixed modal bank with prescribed port forces."""

from dataclasses import dataclass

import numpy as np

from ..core.numeric import numeric
from .bank import ModalBank


def _snapshot(value):
    a = np.asarray(value, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError("Expected finite values")
    return np.frombuffer(a.tobytes(), dtype=np.float64).reshape(a.shape)


def _vector(value, size):
    a = np.asarray(value, dtype=np.float64)
    if a.shape != (size,):
        raise ValueError(f"Expected a vector of length {size}")
    return a


@dataclass(frozen=True, eq=False)
class ModalState:
    """Independent read-only checkpoint in the bank's coordinate order."""

    time_s: float
    q: np.ndarray
    v: np.ndarray

    def __post_init__(self):
        if not np.isfinite(float(self.time_s)):
            raise ValueError("Expected finite time")
        q = _snapshot(self.q)
        if q.ndim != 1:
            raise ValueError("Expected a modal displacement vector")
        object.__setattr__(self, "time_s", float(self.time_s))
        object.__setattr__(self, "q", q)
        object.__setattr__(self, "v", _snapshot(_vector(self.v, q.size)))


@dataclass(frozen=True, eq=False)
class ModalSample:
    state: ModalState
    port_q: np.ndarray
    port_v: np.ndarray
    acceleration: np.ndarray
    generalized_force: np.ndarray
    pressure_pa: float
    energy_j: float


class ModalResponse:
    """Constant trace rows map modal motion to power-conjugate ports."""

    def __init__(self, bank: ModalBank, trace=None):
        self._bank = _snapshot([
            bank.frequency_hz, bank.rt60_s, bank.mass_kg,
            bank.gain_rad, bank.quadrature_gain,
        ])
        self._n = self._bank.shape[1]
        if trace is None:
            trace = bank.per_event_pickup_gains
        self._trace = _snapshot(trace)
        if self._trace.shape[1:] != (self._n,):
            raise ValueError("Expected a port by mode matrix")
        self._k = len(self._trace)

    def rest(self, time_s=0.0) -> ModalState:
        return ModalState(time_s, np.zeros(self._n), np.zeros(self._n))

    def at(self, state: ModalState, end_s, force=None) -> ModalSample:
        """Hold force until end_s, including at readout. None means zero."""
        n, k = self._n, self._k
        if force is None:
            force = np.zeros(k)
        inputs = np.concatenate((
            self._bank.ravel(), _vector(state.q, n), _vector(state.v, n),
            self._trace.ravel(), _vector(force, k),
        ))
        params = [n, k, state.time_s, float(end_s)]
        result = numeric(1101, params, inputs, 4*n + 2*k + 2)
        q, v, a, f = result[:4*n].reshape(4, n)
        y, speed = result[4*n:-2].reshape(2, k)
        return ModalSample(
            ModalState(end_s, q, v), y, speed, a, f,
            float(result[-2]), float(result[-1]),
        )

    def advance(self, state: ModalState, segments) -> ModalState:
        """Replay ordered (absolute end time in seconds, force) pairs."""
        for end_s, force in segments:
            state = self.at(state, end_s, force).state
        return state


def weighted_return(distribution, common_s, local_s) -> np.ndarray:
    """Return velocity to common nodes with positive quadrature weights."""
    b = np.asarray(distribution, dtype=np.float64)
    n, k = b.shape
    inputs = np.concatenate((
        b.ravel(), _vector(common_s, k), _vector(local_s, n),
    ))
    return numeric(1102, [n, k], inputs, n*k).reshape(k, n)
