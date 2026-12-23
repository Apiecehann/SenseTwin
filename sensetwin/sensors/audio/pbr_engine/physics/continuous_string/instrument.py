"""Joint continuous string, local contact, saddle and shared air trial."""

from copy import copy
from dataclasses import dataclass

import numpy as np

from .bank import Ends
from .blade import Projection, input_work
from .coupled import _monitors
from .propagation import Propagator, rule
from .trial import Unresolved


@dataclass(frozen=True)
class State:
    time: float
    q: np.ndarray
    v: np.ndarray
    box: object
    contact: object


@dataclass(frozen=True)
class Step:
    state: State
    saddle_n: np.ndarray
    wet: object
    contact: object
    pick_j: float
    nut_j: float
    drag_j: float
    bridge_j: float
    port_j: float
    change_j: np.ndarray
    strain: float
    iterations: int
    defect_m: float
    events: tuple

    def residuals(self):
        r = self.contact
        string = (self.change_j.sum() + self.drag_j + self.bridge_j
                  - self.nut_j - self.port_j)
        bridge = self.wet.bridge_work_j-self.bridge_j
        pick = self.port_j-r.modal_j
        motion = self.pick_j+r.imposed_j
        return np.array([string, bridge, pick, motion, r.residual_j,
                         self.wet.residual_j])

    def scale(self):
        values = [self.pick_j, self.nut_j, self.drag_j, self.bridge_j,
                  self.contact.heat_j, self.wet.loss_j, *self.change_j]
        return abs(np.asarray(values)).sum()


@dataclass(frozen=True)
class Boundary:
    position: Ends
    speed: Ends
    inertial: Ends


def _boundary(bank, domain, box, drive, t, h, velocity):
    speed = domain.saddle @ box.v
    acc = 2*(velocity-speed)/h
    b = domain.saddle @ box.q + t*(speed+.5*t*acc)
    v = speed+t*acc
    drag = bank.law.drag
    inertial = Ends((drive.acceleration+drag*drive.rate)[1:-1],
                    (acc+drag*v)[1:-1])
    return Boundary(Ends(drive.nut, b), Ends(drive.rate, v), inertial)


def _powers(bank, edge, stress, loads, v, acc):
    left, right = bank.inertia(acc+bank.law.drag*v, edge.inertial)
    effort = (left+stress)[:, 0, 0]+bank.law.tension-loads[1]
    force = loads[2]-bank.world(right+stress)
    rate = edge.speed.nut[1:-1]
    speed = edge.speed.bridge[1:-1]
    drag = 2*bank.law.drag*bank.kinetic(v, Ends(rate, speed)).sum(-1)
    port = (loads[0]*v).sum((1, 2, 3)) + loads[1]*rate
    port += (loads[2]*speed).sum(-1)
    work = np.column_stack((effort*rate, drag, (force*speed).sum(-1), port))
    return force, work


@dataclass(frozen=True)
class Instrument:
    bank: object
    box: object
    blade: object
    accuracy: object
    dynamic: bool = False
    frozen: object = None

    def initial(self, contact, time=0.):
        box = self.box.initial(time_s=time)
        shape = self.bank.shape
        return State(time, np.zeros(shape), np.zeros(shape), box, contact)

    def tension(self, state, drive):
        if self.frozen is not None:
            return self.frozen
        return self.reference(state, drive)

    def reference(self, state, drive):
        load = np.full(len(state.q), self.bank.law.tension, dtype=float)
        if self.dynamic:
            b = self.box.saddle @ state.box.q
            ends = Ends(drive.nut[:1], b[None])
            _, strain = self.bank.gradients(state.q[None], ends)
            load += self.bank.law.axial*strain.mean(-1)[0]
        if not np.all(load > 0):
            raise Unresolved("slack reference")
        return load

    def step(self, start, end, drive):
        if not start.time < end:
            raise ValueError("expected positive instrument interval")
        return _Trial(self, start, end, drive).solve()


class _Trial:
    def __init__(self, instrument, start, end, drive):
        self.bank = bank = instrument.bank
        self.domain = instrument.box
        self.start = start
        self.end = end
        self.blade = instrument.blade
        self.control = instrument.accuracy
        self.h = h = end-start.time
        self.drive = drive
        self.box = self.domain.trial(start.box, h)
        nodes, weights = rule(self.control.order)
        self.history = Projection(nodes)
        self.weights = h*weights
        self.times = h*self.history.knots
        times = start.time+self.times
        times[-1] = end
        self.data = drive(times)
        self.tension = instrument.tension(start, self.data)
        self.squared = bank.frequencies(self.tension)
        self.flow = Propagator(self.squared, bank.law.drag, h, nodes)
        self.free, self.speed = self.flow.free(start.q.ravel(),
                                               start.v.ravel())
        self.contact = copy(start.contact)

    def _iterate(self, q, previous):
        middle = self.box.velocity_m_s + self.box.mobility @ previous
        edge = _boundary(self.bank, self.domain, self.start.box, self.data,
                         self.times[:, None], self.h, middle)
        span = self.start.time, self.end
        panel = self.blade.panel(self.history, self.bank, span, q,
                                 edge.position, self.data.position)
        trial = self.contact.trial([panel])
        loads = self.history.loads(trial.result, self.bank)
        volume, stress, strain = self.bank.forces(
            q, edge.position, self.tension,
        )
        rhs = (volume[1:-1]+loads[0]-self.bank.lifts(edge.inertial))
        force = (rhs/self.bank.mass).reshape(len(rhs), -1)
        updated = self.flow.forced(self.free, force)
        speed = self.flow.velocities(self.speed, force)
        acc = force-self.squared*updated[:-1]-self.bank.law.drag*speed[:-1]
        v = speed.reshape(q[1:].shape)
        saddle, work = _powers(self.bank, edge, stress[1:-1], loads,
                               v[:-1], acc.reshape(rhs.shape))
        mean = self.weights @ saddle/self.h
        velocity = self.box.velocity_m_s + self.box.mobility @ mean
        defect = abs(updated.reshape(q[1:].shape)-q[1:]).max()
        defect = max(defect, self.h*abs(velocity-middle).max())
        self.result = (previous, edge, trial, self.weights @ work,
                       v[-1], strain, panel)
        return updated.reshape(q[1:].shape), mean, defect

    def solve(self):
        q = np.empty((len(self.times), *self.bank.shape))
        q[0] = self.start.q
        q[1:] = self.free.reshape(q[1:].shape)
        previous = np.zeros(3)
        for i in range(1, self.control.iterations+1):
            updated, mean, defect = self._iterate(q, previous)
            error = abs(previous-mean).max()
            if max(defect/self.control.tolerance, error/1e-9) <= 1:
                return self._finish(q, i, defect)
            q[1:], previous = updated, mean
        raise Unresolved(f"{self.end} s saddle/string defect {defect} m")

    def _finish(self, q, count, defect):
        mean, edge, trial, work, v, strain, panel = self.result
        wet = self.box.advance(mean)
        trial.commit()
        state = State(self.end, q[-1].copy(), v, wet.state, self.contact)
        speed = np.stack((self.start.v, v))
        positions = np.stack([self.domain.saddle @ s.q for s in
                              (self.start.box, state.box)])
        velocities = np.stack([self.domain.saddle @ s.v for s in
                               (self.start.box, state.box)])
        ends = Ends(edge.position.nut[[0, -1]], positions)
        rates = Ends(edge.speed.nut[[0, -1]], velocities)
        before, after = self.bank.energy(q[[0, -1]], speed, ends, rates)
        pick = input_work(trial.result, self.drive)
        return Step(state, mean, wet, trial.result, pick, *work, after-before,
                    strain, count, defect, _monitors(panel))
