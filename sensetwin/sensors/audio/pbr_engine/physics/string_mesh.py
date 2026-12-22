"""Prestressed finite differences with prescribed nut and modal bridge."""

from dataclasses import dataclass

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def array(value, shape):
    require(np.isrealobj(value), "expected real data")
    data = np.array(value, dtype=float)
    require(data.shape == shape, "incomplete mechanical data")
    require(np.isfinite(data).all(), "nonfinite mechanical data")
    return data


@dataclass(frozen=True)
class String:
    length_m: float
    kg_per_m: float
    preload_n: float
    axial_rigidity_n: float
    bending_nm2: float
    decay_per_s: float  # amplitude decay
    spans: int
    bridge: np.ndarray  # local xyz rows per mass-normalized body mode
    relaxation_s: float = 0.0

    def check(self, modes):
        props = (self.length_m, self.kg_per_m, self.preload_n,
                 self.axial_rigidity_n, self.bending_nm2)
        require((array(props, (5,)) > 0).all(), "missing string properties")
        require(0 <= self.decay_per_s < np.inf, "invalid loss")
        require(0 <= self.relaxation_s < np.inf, "invalid relaxation")
        require(type(self.spans) is int and self.spans >= 2, "bad mesh")
        trace = array(self.bridge, (3, modes))
        require(trace.any(), "missing bridge participation")
        return trace


@dataclass(frozen=True)
class Body:
    omega: np.ndarray  # angular frequencies, rad/s
    decay_per_s: np.ndarray  # amplitude decay


def check_mesh(body, strings):
    require(len(strings), "missing strings")
    m = np.size(body.omega)
    require(m, "missing body modes")
    omega = array(body.omega, (m,))
    loss = array(body.decay_per_s, (m,))
    require((omega >= 0).all() and (loss >= 0).all(), "active body")
    traces = [s.check(m) for s in strings]
    n = m + 3 * sum(s.spans - 1 for s in strings)
    return omega, loss, traces, n


class Mesh:
    """Order: body modes, interior nodes by string, axial take-ups."""

    def __init__(self, body, strings):
        strings = tuple(strings)
        omega, loss, traces, n = check_mesh(body, strings)
        self.modes = m = len(omega)
        self.ndof = n
        size = n + len(strings)
        self.mass = np.ones(n)
        self.drag = np.zeros(n)
        self.resistance = np.zeros((n, n))
        self.drag[:m] = 2 * loss
        self.k = np.zeros((size, size))
        self.k[:m, :m] = np.diag(omega**2)
        self.preload = np.array([s.preload_n for s in strings])
        self.nodes = []
        self.owner = np.repeat(range(len(strings)),
                               [s.spans for s in strings])
        self.h = np.repeat([s.length_m / s.spans for s in strings],
                           [s.spans for s in strings])
        self.ea = np.array([s.axial_rigidity_n for s in strings])
        rows = [self._span(i, s, traces[i])
                for i, s in enumerate(strings)]
        self.gradient = np.concatenate(rows).reshape(-1, size)
        self.gradient /= np.repeat(self.h, 3)[:, None]

    def _span(self, i, s, trace):
        h = s.length_m / s.spans
        size = len(self.k)
        nodes = np.zeros((s.spans + 1, 3, size))
        nodes[0, 0, self.ndof + i] = -1
        nodes[-1, :, :self.modes] = trace
        start = self.modes + 3 * (np.argmax(self.owner == i) - i)
        width = 3 * (s.spans - 1)
        segment = slice(start, start + width)
        self.mass[segment] = h * s.kg_per_m
        self.drag[segment] = 2 * s.decay_per_s * h * s.kg_per_m
        nodes[1:-1, :, segment] = np.eye(width).reshape(-1, 3, width)
        self.nodes.append(nodes[1:-1])
        diff = np.diff(nodes, axis=0)
        lateral = diff[:, 1:, :self.ndof].reshape(-1, self.ndof)
        loss = s.relaxation_s * s.preload_n / h
        self.resistance += loss * (lateral.T @ lateral)
        bend = np.diff(diff[:, 1:], axis=0).reshape(-1, size)
        self.k += s.bending_nm2 / h**3 * (bend.T @ bend)
        weights = [s.axial_rigidity_n, s.preload_n, s.preload_n]
        flat = diff.reshape(-1, size)
        self.k += (flat.T * np.tile(weights, s.spans)) @ flat / h
        return diff

    def slopes(self, q):
        return (self.gradient @ q).reshape(-1, 3)

    def stretch(self, slope):
        lateral = slope[:, 1:]
        return np.einsum("ij,ij->i", lateral, lateral) / 2

    def tension(self, slope):
        strain = slope[:, 0] + self.stretch(slope)
        return self.preload[self.owner] + self.ea[self.owner] * strain

    def correction(self, old, new):
        """Exact discrete gradient less terms already in linear K."""
        mid = (old + new) / 2
        extra = (self.stretch(old) + self.stretch(new)) / 2
        stress = mid.copy()
        stress[:, 0] = extra
        stress[:, 1:] *= (mid[:, 0] + extra)[:, None]
        stress *= (self.ea[self.owner] * self.h)[:, None]
        return self.gradient.T @ stress.ravel()

    def stored_j(self, q, v):
        slope = self.slopes(q)
        extra = self.stretch(slope)
        stretch = extra * (slope[:, 0] + extra / 2)
        correction = (self.ea[self.owner] * self.h) @ stretch
        kinetic = self.mass @ (v * v) / 2
        preload = self.preload @ q[self.ndof:]
        return kinetic + preload + correction + q @ self.k @ q / 2
