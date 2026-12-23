"""Private iterates for the distributed pick and continuous string."""

from copy import copy
from dataclasses import dataclass

import numpy as np

from ..contact_field.events import roots
from .patch import History
from .trial import Frozen, Unresolved, freeze


@dataclass(frozen=True)
class Opening:
    time: float
    q: np.ndarray
    v: np.ndarray
    contact: object

    @classmethod
    def rest(cls, time, fields, contact):
        return cls(time, np.zeros(fields.size), np.zeros(fields.size),
                   contact)


@dataclass(frozen=True)
class Segment:
    end: Opening
    result: object
    tuning_j: float
    drag_j: float
    port_j: float
    iterations: int
    defect: float
    events: tuple


class Joint(Frozen):
    """One frozen operator. All contact updates use a private successor."""

    def __init__(self, fields, strip, drive, accuracy, dynamic, start, h):
        now = drive(np.array([start.time]))
        tension = freeze(fields, start, now, dynamic)
        super().__init__(fields, drive, tension, accuracy, h)
        self.history = History(self.nodes)
        self.strip = strip

    def segment(self, start, end):
        duration = end-start.time
        if duration <= 0:
            raise ValueError("empty segment")
        try:
            return self._solve(start, end, duration)
        except (ArithmeticError, Unresolved) as exc:
            raise Unresolved(f"[{start.time}, {end}] {exc}") from exc

    def _solve(self, start, end, h):
        flow = self._flow(h)
        times = start.time + h*self.history.knots
        times[-1] = end
        drive = self.drive(times)
        stages = self.drive(times[1:-1])
        free, speed = flow.free(start.q @ self.dual, start.v @ self.dual)
        motion = np.vstack((start.q, free @ self.basis.T))
        contact = copy(start.contact)
        for index in range(1, self.accuracy.iterations+1):
            panel = self.history.panel(
                self.strip, self.fields, (start.time, end), motion, drive,
            )
            trial = contact.trial([panel])
            loads = self.history.project(trial.result)
            volume, excess = self.fields.volume(
                motion[1:-1], stages, self.tension,
            )
            force = (volume+loads[:, :-1]) @ self.basis
            modes = flow.forced(free, force)
            updated = modes @ self.basis.T
            defect = abs(updated-motion[1:]).max()
            if defect <= self.accuracy.tolerance:
                break
            motion[1:] = updated
        else:
            raise Unresolved(f"iterations={index} defect={defect} m")

        vel = flow.velocities(speed, force)
        acc = force-self.squared*modes[:-1]-self.fields.law.drag*vel[:-1]
        v = vel @ self.basis.T
        work = self._work(stages, excess, v[:-1], acc, loads, h)
        trial.commit()
        # Keep the exact displacement used to close the local history.
        closing = Opening(end, motion[-1].copy(), v[-1], contact)
        events = _monitors(panel)
        return Segment(closing, trial.result, *work, index, defect, events)

    def _flow(self, h):
        return self.kernel if h == self.h else self.make_kernel(h)

    def _work(self, drive, excess, v, acc, loads, h):
        tuning, drag = self.fields.boundary_power(
            drive, excess, v, acc @ self.basis.T,
        )
        tuning -= loads[:, -1]*drive.rate
        velocities = np.column_stack((v, drive.rate))
        port = (velocities*loads).sum(-1)
        return h*self.weights @ np.column_stack((tuning, drag, port))


def _work(segment):
    r = segment.result
    return np.array([-r.imposed_j, segment.tuning_j, segment.drag_j,
                     r.heat_j, r.modal_j, segment.port_j, r.residual_j])


def _sample(fields, state, drive):
    now = drive(np.array([state.time]))
    strings, bridge, strain = fields.storage(state.q, state.v, now)
    return (state.v[-1], state.q[-1], strings.sum()+bridge,
            strings[1:].sum(), strain)


def _crossings(panel, x, y):
    gap = panel.sample(x, y).motion[2]
    times = list(map(panel.at, roots(gap.coef)))
    if gap(1.) == 0. and np.any(gap.coef):
        times.append(panel.end)
    return tuple(times)


def _monitors(panel):
    a, b, c, d = panel.bounds
    return tuple(_crossings(panel, x, (c+d)/2) for x in (a, (a+b)/2, b))


def _events(parts):
    return tuple(np.array(sum(track, ())) for track in
                 zip(*(part.events for part in parts), strict=True))


def _advance(interval, state, t, segments):
    grid = np.linspace(state.time, t, interval.accuracy.subdivisions+1)
    for end in grid[1:]:
        item = interval.segment(state, end)
        segments.append(item)
        state = item.end
    return state


def _record(fields, drive, states, groups):
    samples = [_sample(fields, state, drive) for state in states]
    names = ("pressure", "bridge", "energy", "second_energy", "strain")
    data = dict(zip(names, np.array(samples).T, strict=True))
    work = np.array([sum(map(_work, group)) for group in groups])
    names = ("pick_work", "nut_work", "drag", "heat", "modal", "port",
             "interface_error")
    totals = np.vstack((np.zeros(len(names)), work.cumsum(axis=0)))
    data.update(zip(names, totals.T, strict=True))
    stored = [group[-1].result.closing_j for group in groups]
    data["storage"] = np.r_[groups[0][0].result.opening_j, stored]
    data["energy"] += data["storage"]
    data["history"] = np.array([(s.q, s.v) for s in states])
    return data


def _clock(times, start):
    if len(times) < 2 or times[0] != start.time:
        raise ValueError("expected contiguous observation times")
    if not np.all(np.diff(times) > 0):
        raise ValueError("expected increasing observation times")


def candidate(fields, strip, drive, accuracy, dynamic, start, times):
    """Trial a block. Keep opening state untouched even on success."""
    times = np.asarray(times)
    _clock(times, start)
    h = (times[1]-times[0])/accuracy.subdivisions
    interval = Joint(fields, strip, drive, accuracy, dynamic, start, h)
    states, groups = [start], []
    for t in times[1:]:
        group = []
        states.append(_advance(interval, states[-1], t, group))
        groups.append(group)
    data = _record(fields, drive, states, groups)
    parts = [s for group in groups for s in group]
    return dict(data, time=times, end=states[-1], events=_events(parts),
                iterations=max(s.iterations for s in parts),
                defect=max(s.defect for s in parts))
