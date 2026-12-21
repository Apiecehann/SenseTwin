"""Test-only driven local rotations using the production audit and field."""

from ctypes import CDLL, c_int

import numpy as np

from sensetwin.sensors.audio.pbr_engine.render import native_string as ns
from sensetwin.sensors.audio.pbr_engine.render.string_session import (
    StringBlock,
)

from . import graph_bench as g


def parameters(b, u):
    ports = b._ports(ns.DT)
    z = np.zeros((b.mesh.modes, b.mesh.modes))
    for trace, _, impedance in ports:
        z += trace.T @ impedance @ trace
    blade = ns._model(b, False)[0]
    node = b.node[:, :len(u)] @ u
    return np.concatenate((node, z, blade, *ns._air(b, ports)), axis=None)


class Diagnostic:
    def __init__(self, path, model, tip, parts=1):
        self.state = model.recorder(tip)._live._state
        assert ns._supported(self.state)
        b = self.state.bridge
        self.u, self.model = g.pack(model.body, model.strings, b.q,
                                    b.v, parts)
        self.params = parameters(b, self.u)
        cavity, outside = (load.state for load in b.loads)
        self.count = len(model.strings)
        self.dims = self.count, parts, cavity._x.size, outside._w.size
        assert parts > 0 and outside._w.size <= 512
        self.drive = CDLL(str(path)).graph_drive
        vector = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        self.drive.argtypes = [vector]*5 + [c_int]*5

    def render(self, nuts, tips):
        b = self.state.bridge
        n = len(self.u)
        opening = self.state.balance()
        start = self.state.sample
        coords = (b.q[n:], *ns._coordinates(b)[2:],
                  b.loads[-1].state.radiated_j)
        terminal = np.concatenate(coords, axis=None)
        inputs = np.column_stack((nuts, tips)).astype(float, order="C")
        assert inputs.shape == (len(tips), self.count + 3)
        rows = np.empty((len(tips), self.count + 10 + b.mesh.modes))
        error = self.drive(self.model, terminal, self.params,
                           inputs, rows, *self.dims, len(rows))
        if error:
            raise ValueError(f"driven solve failed at {start+error-1}")
        assert np.isfinite(rows).all()
        self.commit(terminal)
        pressure = ns._pressure(self.state.field, rows[:, -1])
        steps = tuple(ns._interval(r, b.mesh.modes) for r in rows)
        self.state.sample += len(rows)
        return StringBlock(start, pressure, steps, opening,
                           self.state.balance(), b.tension_n)

    def commit(self, terminal):
        n = len(self.u)
        _, _, scale, q, v = self.model[3:3+5*n].reshape(5, n)
        nuts, rest = np.split(terminal, [self.count])
        full = np.concatenate((self.u @ (q / scale), nuts, self.u @ v, rest))
        ns._commit(self.state.bridge, full)
