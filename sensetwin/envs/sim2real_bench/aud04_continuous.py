"""Strict one-way replay of accepted A04 intervals into shared air."""

from dataclasses import dataclass, field
from functools import partial
from math import floor
from typing import NamedTuple

import numpy as np

from sensetwin.sensors.audio.pbr_engine.physics.shared_air_audit import (
    _field_error, _ratio,
)
from .aud04_continuous_geometry import Model
from .aud04_continuous_step import Trial
from .aud04_graph import compile_scene
from .audio_publication import require
from .physical_frame import HZ
from .physical_scene import SCRAPE


@dataclass(frozen=True)
class Limits:
    relative: float = .001
    pressure_pa: float = 1e-5
    energy_j: float = 1e-9
    velocity: float = 1e-7
    position: float = 1e-11
    impulse: float = 1e-7
    max_level: int = 2


class Peaks(NamedTuple):
    position: float = 0.
    velocity: float = 0.
    work: float = 0.
    air: float = 0.


@dataclass
class Evidence:
    start: float
    end: float
    level: int
    time_peaks: Peaks = Peaks()
    space_peaks: Peaks = Peaks()
    slip_j: float = 0.
    work: tuple = ()
    impulses: list = field(default_factory=list)
    failure: str = ""

    @property
    def time_error(self):
        return max(self.time_peaks)

    @property
    def space_error(self):
        return max(self.space_peaks)


class Rejected(ArithmeticError):
    def __init__(self, evidence, cause):
        self.history = tuple(evidence)
        super().__init__(f"A04 interval rejected ({cause}) {evidence}")


def _peaks(previous, a, b, limits):
    x, y = a.state.solid, b.state.solid
    current = Peaks(
        _ratio(x.q, y.q, limits, limits.position),
        _ratio(x.v, y.v, limits, limits.velocity),
        _ratio(a.work, b.work, limits, limits.energy_j),
        _field_error(x.air, y.air, limits),
    )
    return Peaks(*map(max, previous, current))


def _integrate(trial, left, right, steps):
    for i in range(steps):
        a = left + (right-left)*i/steps
        b = left + (right-left)*(i+1)/steps
        trial.step((a, b))


def _compare(trials, span, report, limits):
    slow, fast, fine = trials
    steps = 2**report.level
    _integrate(slow, *span, steps)
    _integrate(fast, *span, 2*steps)
    _integrate(fine, *span, 2*steps)
    report.time_peaks = _peaks(report.time_peaks, slow, fast, limits)
    report.space_peaks = _peaks(report.space_peaks, fast, fine, limits)


def _knots(start, dt, rate):
    """Cuts at field ticks strictly inside this physical partition."""
    left = floor(start*rate + 1e-8) + 1
    stop = int(np.ceil((start+dt)*rate - 1e-8))
    unit = (np.arange(left, stop)/rate - start) / dt
    return np.r_[0., unit, 1.]


def _norms(errors):
    return max((max(e) for e in errors.values()), default=0.)


def _inspect(trials, history, limits):
    report = history[-1]
    for trial in trials:
        report.impulses.append(trial.verify())
    fine = trials[-1]
    report.work = tuple(map(float, fine.work))
    report.slip_j = report.work[5]
    errors = [_norms(e) for e in report.impulses]
    if min(errors) > limits.impulse:
        report.failure = "incompatible estimated contact impulses"
        raise Rejected(history, report.failure)
    passed = max(report.time_error, report.space_error) <= 1
    energy = report.slip_j + abs(report.work[-1])
    return all((passed, energy <= limits.energy_j,
                max(errors) <= limits.impulse))


def _partition(trials, part, rate, evidence, limits):
    start = trials[0].state.time
    report = Evidence(start, start + part.dt, trials[0].level)
    evidence.append(report)
    for trial in trials:
        trial.open(part)
    knots = _knots(start, part.dt, rate)
    for span in zip(knots, knots[1:]):
        _compare(trials, span, report, limits)
    return _inspect(trials, evidence, limits)


def _parts(frame, origin):
    for candidate in frame.candidates:
        require(candidate.reaction is None, "expected one-way drive")
        for part in candidate.motion:
            yield candidate.start - origin + part.start, part


def _check_start(trial, start):
    require(abs(start - trial.state.time) < 1e-10,
            f"discontinuous A04 clock at {start:g} s")


def _frame(trials, frame, session, evidence):
    for start, part in _parts(frame, session.origin):
        _check_start(trials[0], start)
        if not _partition(trials, part, session.rate, evidence,
                          session.limits):
            return False
    end = (frame.index + 1)/HZ
    _check_start(trials[0], end)
    return True


def _publish(trial, frame, session, emit):
    for _, part in _parts(frame, session.origin):
        trial.open(part)
        knots = _knots(trial.state.time, part.dt, session.rate)
        for left, right in zip(knots, knots[1:]):
            _emit(trial, session.rate, emit)
            _integrate(trial, left, right, 2**trial.level)


def _emit(trial, rate, emit):
    tick = trial.state.time * rate
    if abs(tick - round(tick)) < 1e-8:
        query = partial(trial.air.observe, trial.state.solid.air)
        emit(round(tick)/rate, query)


class Advance:
    """Keep refinements independent, including their entire wave history."""

    rate = 48000

    def __init__(self, model, origin, limits=Limits(), *, device="cpu"):
        self.model = model
        self.device = device
        self.origin = origin
        self.limits = limits
        self.level = 0
        self.openings = (None, None, None)
        self.frames = ()
        self.evidence = ()

    def _trials(self, level):
        states = self.openings if self.level == level else (None,)*3
        return tuple(Trial(self.model, grid, state, device=self.device)
                     for grid, state in zip((level, level, level+1), states))

    def _attempt(self, level, frame, evidence):
        trials = self._trials(level)
        if self.level != level:
            for old in self.frames:
                require(_frame(trials, old, self, evidence),
                        "failed history refinement")
        opening = trials[-1].state
        passed = _frame(trials, frame, self, evidence)
        return passed, trials, opening

    def _checked(self, level, frame, history):
        try:
            result = self._attempt(level, frame, history)
        except Rejected:
            raise
        except (ValueError, ArithmeticError) as exc:
            _record_failure(history, level, exc)
            return (False,), str(exc)
        return result, "space, time or interface work"

    def _accepted(self, frame, history):
        cause = "refinement unavailable"
        for level in range(self.level, self.limits.max_level):
            result, cause = self._checked(level, frame, history)
            if result[0]:
                return level, result[1], result[2]
        raise Rejected(history, cause)

    def __call__(self, frame, emit):
        require(frame.index == len(self.frames), "out-of-order A04 frame")
        history = []
        level, trials, opening = self._accepted(frame, history)
        # Replay only after the whole frame passes, with bounded field RAM.
        delivery = Trial(self.model, level+1, opening, device=self.device)
        _publish(delivery, frame, self, emit)
        self.level = level
        self.openings = tuple(t.state for t in trials)
        self.frames += (frame,)
        self.evidence = tuple(history)


def _record_failure(history, level, exc):
    if history and history[-1].level == level:
        history[-1].failure = str(exc)


def build(drive, *, device="cpu"):
    scene = drive.scene
    require(scene["task"] == SCRAPE, "expected A04 drive")
    require(scene["initial"] == "settled, no acoustic history",
            "missing settled acoustic opening")
    assembly = compile_scene().assembly
    origin = float(scene["origin"])
    return Advance(Model(scene, assembly), origin, device=device)


def build_cuda(drive):
    """Offline generator entry point for CUDA air propagation."""
    return build(drive, device="cuda:0")
