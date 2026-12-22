"""Staged FP64 response blocks and lazy views of accepted intervals."""

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from ..physics.string_bridge import Interval
from ..physics.string_mesh import require
from ..physics.string_pick import Pick
from .compiled_model import _buffers, calibrate, compile_model
from .native_batch import numeric
from .string_session import Balance, StringBlock


DIAGNOSTICS = (
    "mechanical_substeps", "port_iterations", "fallback", "fallback_ns",
    "sample_ns", "entry", "refined", "crossing", "interval_trials",
    "reduced_trials", "entry_retry", "forced", "port_limit",
    "refresh_limit", "endpoint_residual",
)


def _interval(row, modes):
    split = len(row) - 7 - modes
    return Interval(row[:3], row[3:split], row[split:-7], *row[-7:-3],
                    tuple(row[-3:-1]))


@dataclass(frozen=True)
class Intervals(Sequence):
    rows: np.ndarray
    modes: int
    diagnostics: np.ndarray | None
    totals: np.ndarray
    cavity: bool

    def __len__(self):
        return len(self.rows)

    def __add__(self, other):
        return tuple(self) + tuple(other)

    def _decode(self, row):
        step = _interval(row, self.modes)
        if not self.cavity:
            return replace(step, acoustic_work_j=(row[-2],))
        return step

    def __getitem__(self, key):
        if isinstance(key, slice):
            return tuple(self._decode(row) for row in self.rows[key])
        return self._decode(self.rows[key])


def _balance(values, cavity):
    return Balance(values[0], (values[1],) if cavity else (), *values[2:4])


def _initial(state, outside):
    if "bridge" not in vars(state):
        return state.inputs[3], None, None
    bridge = state.bridge
    old = bridge.loads[-1].state
    outside.state._x[:] = old._x
    outside.state._v[:] = old._v
    outside.state.radiated_j = old.radiated_j
    return bridge.tip, bridge.q, bridge.v


def _location(start, exc):
    offset = getattr(exc, "error_index", -1)
    if offset < 0:
        return f"block {start}"
    return f"absolute sample {start+offset} in block {start}"


def _solve(args, inputs, size, start):
    try:
        return numeric(300, args, inputs, size)
    except RuntimeError as exc:
        where = _location(start, exc)
        raise ValueError(f"crossing or numeric failure at {where}, "
                         f"{exc}") from exc
    except ValueError as exc:
        where = _location(start, exc)
        raise ValueError(f"invalid solve, slack or pick step at "
                         f"{where}, {exc}") from exc


class Response:
    def __init__(self, state, policy, diagnostics):
        body, wires, pick, _, data, _, trace, paths, loads = state.inputs
        require(type(pick) is Pick, "unsupported pick")
        require(len(loads) <= 1, "at most one cavity")
        require(policy in ("A", "B", "full"), "unknown response policy")
        self.policy = int(policy == "B") + 2*int(policy == "full")
        self.diagnostics = bool(diagnostics)
        self.cavity = bool(loads)
        outside, taps = calibrate(data, paths, trace)
        tip, q, v = _initial(state, outside)
        b = compile_model(body, wires, pick, tip, (*loads, outside),
                          q=q, v=v)
        self.model = b
        self.receivers = len(taps)
        self.delay = int(max(taps[:, 0]))
        self.pending = np.zeros((self.delay+4)*self.receivers)
        parts = b.half, b.params, b.transform, b.audit, taps
        self.coefficients = np.concatenate(parts, axis=None)
        state.filters = taps
        vars(state).pop("field", None)

    def submit(self, start, nuts, tips):
        b = self.model
        count = len(tips)
        width = b.count+10+b.modes
        spans = b.count+(b.dof-b.modes)//3
        sizes = (
            2*b.dof, b.state.size, 2*b.dof+b.count+3, 4, 8+spans,
            count*self.receivers,
            self.pending.size, count*width,
            count*len(DIAGNOSTICS)*self.diagnostics,
        )
        args = (
            b.count, b.modes, b.dof, b.cavity, b.poles, count, self.policy,
            b.whole.size, self.delay, int(self.diagnostics), self.receivers,
        )
        inputs = np.concatenate((
            self.coefficients, b.whole, b.state, self.pending,
            np.column_stack((nuts, tips)),
        ), axis=None)
        output = _solve(args, inputs, sum(sizes), start)
        return _buffers(output, sizes)

    def render(self, state, nuts, tips):
        b = self.model
        result = self.submit(state.sample, nuts, tips)
        modal, air, coords, totals, energy, pa, pending, rows, stats = result
        opening = _balance(energy, self.cavity)
        closing = _balance(energy[4:], self.cavity)
        diagnostics = None
        if self.diagnostics:
            diagnostics = stats.reshape(-1, len(DIAGNOSTICS))
        steps = Intervals(rows.reshape(len(tips), -1), b.modes, diagnostics,
                          totals, self.cavity)
        pressure = pa.reshape(len(tips), self.receivers)
        block = StringBlock(state.sample, pressure, steps, opening,
                            closing, energy[8:])
        terminal = np.concatenate((coords, air[b.count+3:]))
        state.publish(terminal)
        offset = 3+3*b.dof
        b.whole[offset:offset+modal.size] = modal
        b.state[:] = air
        self.pending[:] = pending
        state.sample += len(tips)
        return block
