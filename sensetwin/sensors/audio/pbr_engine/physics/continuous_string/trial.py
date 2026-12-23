"""Private continuous-string trials. Publication needs a refinement audit."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from .propagation import Propagator, rule


@dataclass(frozen=True)
class Accuracy:
    subdivisions: int
    order: int
    tolerance: float
    iterations: int = 32

    def __post_init__(self):
        if min(self.order, self.iterations, self.subdivisions) < 1:
            raise ValueError("positive trial budgets required")
        if not 0 < self.tolerance < np.inf:
            raise ValueError("positive finite displacement tolerance required")


@dataclass(frozen=True)
class State:
    q: np.ndarray
    v: np.ndarray
    work: np.ndarray


class Unresolved(RuntimeError):
    """The caller must discard this trial."""


class Frozen:
    """A frozen operator shared by every retry within one interval."""

    def __init__(self, fields, drive, tension, accuracy, h):
        self.fields = fields
        self.drive = drive
        self.tension = tension
        self.accuracy = accuracy
        self.nodes, self.weights = rule(accuracy.order)
        self.squared, self.basis, self.dual = fields.modes(tension)
        self.h = h
        self.kernel = self.make_kernel(h)
        self.count = 0
        self.defect = 0.

    def make_kernel(self, h):
        drag = self.fields.law.drag
        return Propagator(self.squared, drag, h, self.nodes)


class Interval(Frozen):
    def iterate(self, flow, free, drive):
        q = free[:-1] @ self.basis.T
        for iteration in range(1, self.accuracy.iterations+1):
            loads = self.fields.residual(q, drive, self.tension)
            force = loads[0] @ self.basis
            modes = flow.forced(free, force)
            updated = modes[:-1] @ self.basis.T
            defect = abs(updated-q).max()
            if defect <= self.accuracy.tolerance:
                self.count = max(self.count, iteration)
                self.defect = max(self.defect, defect)
                return modes, force, loads
            q = updated
        raise Unresolved(f"iterations={iteration} defect={defect} m")

    def step(self, start, t, h):
        flow = self.kernel if h == self.h else self.make_kernel(h)
        drive = self.drive(t + h*self.nodes)
        free, speed = flow.free(start.q @ self.dual, start.v @ self.dual)
        modes, force, loads = self.iterate(flow, free, drive)
        vel = flow.velocities(speed, force)
        drag = self.fields.law.drag
        acc = force - self.squared*modes[:-1] - drag*vel[:-1]
        q = modes[-1] @ self.basis.T
        v = vel @ self.basis.T
        power = self.fields.power(drive, loads[1], loads[3], v[:-1],
                                  acc @ self.basis.T)
        work = start.work + h*(self.weights @ power)
        return State(q, v[-1], work), loads[2]

    def split(self, start, end, gap, t, h):
        patch = self.fields.patch
        edges = self.drive(np.array([t, t+h])).position.copy()
        edges -= np.array([start.q @ patch, end.q @ patch])
        values = np.r_[edges[0], gap, edges[1]]
        changes = np.flatnonzero(np.diff(values > 0))
        if not changes.size:
            return None, []
        return contact_split(values, changes, self.nodes, t, h)

    def advance(self, state, t, h, depth=0):
        if depth > 16:
            raise Unresolved(f"unresolved contact at {t} s over {h} s")
        end, gap = self.step(state, t, h)
        cut, roots = self.split(state, end, gap, t, h)
        if cut is None:
            return end, roots
        mid, before = self.advance(state, t, cut, depth+1)
        end, after = self.advance(mid, t+cut, h-cut, depth+1)
        return end, before + after


def contact_split(values, changes, nodes, t, h):
    knots = np.r_[0., nodes, 1.]
    curve = np.polynomial.Polynomial.fit(knots, values, len(knots)-1)
    roots = []
    for i in changes:
        r = crossing(curve, knots, values, i)
        if 1e-12 < min(r, 1-r)*h:
            return r*h, []
        roots.append(t+r*h)
    return None, roots


def crossing(curve, knots, values, i):
    # Exact endpoint data avoid sign flips from polynomial round-off.
    def gap(x):
        if x == knots[i]:
            return values[i]
        if x == knots[i+1]:
            return values[i+1]
        return curve(x)
    return brentq(gap, knots[i], knots[i+1])


def freeze(fields, state, now, dynamic):
    law = fields.law
    _, strain = fields.gradients(state.q[None], now.nut)
    return law.tension + dynamic*law.axial*strain[0].mean(-1)


def material_jump(fields, state, now, interval):
    change = interval.dual @ interval.basis.T
    q, v = state.q @ change, state.v @ change
    before = fields.observe(state.q, state.v, now)[3]
    after = fields.observe(q, v, now)[3]
    return abs(q-state.q).max(), abs(v-state.v).max(), abs(after-before)


def sample(interval, state, t, events, steps):
    for j in range(steps):
        at = t+j*interval.h
        try:
            state, roots = interval.advance(state, at, interval.h)
        except Unresolved as error:
            raise Unresolved(f"[{at}, {at+interval.h}] {error}") from error
        events.extend(roots)
    return state


def simulate(fields, drive, accuracy, dynamic, times, period):
    """Restart from rest. Keep the full modal history for error estimates."""
    state = State(np.zeros(fields.size), np.zeros(fields.size), np.zeros(3))
    history = np.zeros((len(times), 2, fields.size))
    rows = np.zeros((len(times), 10))
    jump = np.zeros(3)
    defect = count = 0
    events = []
    h = (times[1]-times[0])/accuracy.subdivisions
    for i, t in enumerate(times):
        now = drive(np.array([t]))
        if i % period == 0:
            tension = freeze(fields, state, now, dynamic)
            interval = Interval(fields, drive, tension, accuracy, h)
            delta = material_jump(fields, state, now, interval)
            jump = np.maximum(jump, delta)
        history[i] = state.q, state.v
        rows[i, :7] = fields.observe(state.q, state.v, now)
        rows[i, 7:] = state.work
        steps = accuracy.subdivisions * (i+1 < len(times))
        state = sample(interval, state, t, events, steps)
        defect = max(defect, interval.defect)
        count = max(count, interval.count)
    names = ("pressure", "bridge", "force", "energy", "second_energy",
             "strain", "indentation", "pick_work", "nut_work", "heat")
    return dict(zip(names, rows.T, strict=True), time=times, history=history,
                events=np.asarray(events), jump=jump, defect=defect,
                iterations=count)
