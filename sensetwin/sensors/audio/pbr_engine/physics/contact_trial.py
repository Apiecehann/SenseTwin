"""Prescribed point-contact force histories for modal replay."""

from dataclasses import dataclass
from operator import index

import numpy as np

from ..core.numeric import numeric
from .linear_response import ModalState, _snapshot, _vector


@dataclass(frozen=True, eq=False)
class ContactHistory:
    """Gaps use positive compression. Work and heat are per interval."""

    state: ModalState
    end_s: np.ndarray
    force_n: np.ndarray
    compression_m: np.ndarray
    drive_j: np.ndarray
    port_j: np.ndarray
    heat_j: np.ndarray
    residual_j: np.ndarray

    @property
    def segments(self):
        """Replay with the same trace via ModalResponse.advance."""
        return zip(self.end_s, self.force_n, strict=True)


class ContactTrial:
    """One fixed normal trace with optional scalar tangential trace."""

    def __init__(self, bank, trace, stiffness, friction=0.):
        self._bank = _snapshot([
            bank.frequency_hz, bank.rt60_s, bank.mass_kg,
        ])
        self._k = float(stiffness)
        self._mu = float(friction)
        self._ports = 2 if self._mu else 1
        self._n = self._bank.shape[1]
        self._trace = _snapshot(trace)
        if self._trace.shape != (self._ports, self._n):
            raise ValueError("Expected one trace per contact direction")

    def solve(self, state, knots, *, max_step_s, event_s, capacity=8192):
        """Use absolute seconds, approach (m), tangential travel (m).

        Both duration limits are in seconds. The first knot must coincide
        with the checkpoint. A failed interval reports its right knot index.
        """
        path = _snapshot(knots)
        if path.ndim != 2 or path.shape[1] != 3:
            raise ValueError("Expected motion triples")
        if len(path) < 2 or path[0, 0] != state.time_s:
            raise ValueError("Missing motion from checkpoint")
        return self._submit(state, path, max_step_s, event_s, index(capacity))

    def _submit(self, state, path, step, event, capacity):
        n = self._n
        trace = np.zeros((2, n))
        trace[:self._ports] = self._trace
        inputs = np.concatenate((
            self._bank.ravel(), _vector(state.q, n), _vector(state.v, n),
            trace.ravel(), path.ravel(),
        ))
        params = [n, len(path), capacity, self._k, self._mu, step, event]
        raw = numeric(1104, params, inputs, 1+2*n+9*capacity)
        q, v = raw[1:1+2*n].reshape(2, n)
        end = ModalState(path[-1, 0], q, v)
        rows = _snapshot(raw[1+2*n:].reshape(-1, 9)[:int(raw[0])])
        return ContactHistory(
            end, rows[:, 0], rows[:, 1:1+self._ports], rows[:, 3:5],
            *rows[:, 5:].T,
        )
