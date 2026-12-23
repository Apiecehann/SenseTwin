"""Replayable proposals on accepted drive partitions with strict gates."""

from dataclasses import dataclass, replace
from functools import partial

import numpy as np

from ..shared_air import AirCFL
from .assessment import Limits, balance, compare, measure
from .trial import Unresolved


@dataclass(frozen=True)
class Continuation:
    model: object
    state: object


@dataclass(frozen=True)
class Record:
    continuations: dict
    drives: tuple
    samples: tuple
    level: object


def _cuts(start, end, rate):
    a = round(start*rate)
    for i in range(a, round(end*rate)+1):
        if start+1e-12 < i/rate < end-1e-12:
            yield i/rate
    yield end


def _connected(start, state):
    if abs(start-state) > 1e-11:
        raise ValueError("missing instrument partition")


def _ticks(track, state, rate, count):
    for start, end, drive in track:
        _connected(start, state)
        for stop in _cuts(start, end, rate):
            yield np.linspace(state, stop, count+1)[1:], drive
            state = stop


def _aligned(time, rate):
    return abs(time-round(time*rate)/rate) <= 1e-12


def _advance(model, state, times, drive, group):
    for time in times:
        item = model.step(state, time, drive)
        state = item.state
        group.append(item)
    return state


def _complete(steps, rows):
    if steps or not rows:
        raise ValueError("drive does not end on observation clock")
    balance(rows)


def _collect(initial, track, rate, probes, output):
    model, state = initial.model, initial.state
    opening = track[0][2](np.array([state.time]))
    frozen = replace(model, frozen=model.tension(state, opening))
    steps, rows = [], []
    ticks = _ticks(track, state.time, rate, model.accuracy.subdivisions)
    for times, drive in ticks:
        state = _advance(frozen, state, times, drive, steps)
        if _aligned(state.time, rate):
            rows.append(measure(model, steps, probes))
            output(state.box.air)
            steps = []
    _complete(steps, rows)
    return Continuation(model, state), tuple(rows)


def _discard(air):
    pass


def _validate(report):
    failed = {k: v for k, v in report.items() if not v <= 1}
    if failed:
        raise Unresolved(f"normalized errors {failed}")


class Proposal:
    def __init__(self, session, record, token, samples, attempts):
        self.session = session
        self.previous = session.record
        self.record = record
        self.token = token
        self.samples = samples
        self.attempts = attempts

    def commit(self, token):
        if self.session.record is not self.previous or token is not self.token:
            raise ValueError("stale instrument proposal")
        self.session.record = self.record

    def rollback(self):
        if self.session.record is self.record:
            self.session.record = self.previous

    def publish(self, emit):
        if self.session.record is not self.record:
            raise ValueError("uncommitted instrument")
        model = self.record.continuations["fine"].model
        for air in self.samples:
            emit(air.time_s, partial(model.box.air.observe, air))


class Session:
    """Use an immutable drive tuple for replay from the settled opening."""

    def __init__(self, setup, grid, rate, budget, probes, limits=Limits()):
        if min(rate, budget) <= 0:
            raise ValueError("positive rate and refinement budget required")
        self.setup = setup
        self.record = Record({}, (), (), grid)
        self.rate = rate
        self.budget = budget
        self.probes = probes
        self.limits = limits

    def _run(self, initial, track, output=_discard):
        return _collect(initial, track, self.rate, self.probes, output)

    def _opening(self, name, coarse, grid):
        record = self.record
        if record.continuations and record.level == coarse:
            return record.continuations[name]
        initial = Continuation(*self.setup(grid))
        history = zip(record.drives, record.samples, strict=True)
        for track, published in history:
            initial, replay = self._run(initial, track)
            _validate(compare(replay, published, self.limits))
        return initial

    def _trial(self, track, coarse, report):
        fine = coarse.finer()
        start = self._opening("fine", coarse, fine)
        output = [start.state.box.air]
        end, values = self._run(start, track, output.append)
        successors = dict(fine=end)
        for key, grid in fine.probes(coarse):
            report["checking"] = key
            origin = self._opening(key, coarse, grid)
            successors[key], data = self._run(origin, track)
            report[key] = compare(data, values, self.limits)
            _validate(report[key])
        record = self.record
        after = Record(successors, (*record.drives, track),
                       (*record.samples, values), coarse)
        return after, output[:-1]

    def proposal(self, track, token):
        track = tuple(track)
        if not track:
            raise ValueError("missing instrument drive")
        return self._refine(track, token)

    def _refine(self, track, token):
        coarse = self.record.level
        attempts = []
        for _ in range(self.budget):
            report = dict(grid=coarse.finer(), checking="fine")
            attempts.append(report)
            try:
                record, samples = self._trial(track, coarse, report)
                return Proposal(self, record, token, samples, attempts)
            except (AirCFL, ArithmeticError, Unresolved) as exc:
                report["failure"] = str(exc)
                coarse = coarse.finer()
        span = track[0][0], track[-1][1]
        raise Unresolved(f"instrument interval {span} s, trials {attempts}")
