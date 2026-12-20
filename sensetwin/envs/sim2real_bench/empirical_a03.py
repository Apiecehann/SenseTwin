"""Opt-in A03 normal impacts. All acoustic priors await calibration."""

from collections import defaultdict, deque
from dataclasses import dataclass, replace
from math import ceil, dist, hypot

import numpy as np

from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR
from sensetwin.sensors.audio.pbr_engine.render.particle_calibration import (
    Drive, Mark, Reference, require,
)

from sensetwin.sensors.audio.pbr_engine.render.tin_shell import (
    DiagnosticStream, SandStream, ShearStream, Tin, TinStream,
)

from .aud03_acoustics import Calibration, Mixer, Response
from .aud03_fill import FILLS, FLOOR, HEIGHT, LID, LOAD, RADIUS
from .strict_recording import MIC, SR, WIDTH


LEGACY = "empirical:a03:normal:v1"
SHOWERS = "empirical:a03:tin:v2"
ROLLING = "empirical:a03:tin:v3"
VERSION = "empirical:a03:tin:v4"
DIAGNOSTIC = "empirical:a03:tin:v5"
EMPIRICAL = (LEGACY, SHOWERS, ROLLING, VERSION, DIAGNOSTIC)
GRAIN = .00010
SHELL_KG = .060
TIN = Tin(RADIUS, HEIGHT, HEIGHT - FLOOR - LID, SHELL_KG, LOAD,
          density=7850., young=200e9, poisson=.3)
MIN_SPEED = .03
MAX_SPEED = 5.


@dataclass(frozen=True)
class Empirical(Calibration):
    """Discriminate assumed parameters from measured losses."""


def _priors(process, radius, energy, yield_ratio, marks):
    # Two anchors encode a constant yield over the supported speed band.
    for speed, mark in zip((MIN_SPEED, MAX_SPEED), marks, strict=True):
        drive = Drive(process, energy, speed, radius)
        yield Reference(VERSION, drive, energy * yield_ratio, (mark,))


def factory(ctx):
    """No assignment, script state or recorded sounds enter the model."""
    center = (.47, .045, .12)
    coverage = .36
    distance = dist(center, MIC) + coverage
    delay = ceil(distance * SR / C_AIR)
    response = Response(
        VERSION, center, coverage, MIC, SR,
        (0.,) * delay + (.25 / distance,),
    )
    grain = _priors("grain", GRAIN, 2e-7, 6e-7,
                    (Mark(SR / 6, 6), Mark(SR / 5, 5)))
    bead = _priors("bead", FILLS[2].radius, .002, 5e-5,
                   (Mark(SR / 13, 13), Mark(SR / 9, 9)))
    return Empirical(VERSION, "bench-a03", 103, GRAIN,
                     (*grain, *bead), (response,), None)


def diagnostic_factory(ctx):
    """Opt-in listening comparison with suspected rolling drift excluded."""
    base = factory(ctx)
    refs = tuple(replace(r, recording=DIAGNOSTIC) for r in base.references)
    path, = base.paths
    return replace(base, reference=DIAGNOSTIC, references=refs,
                   paths=(replace(path, recording=DIAGNOSTIC),))


@dataclass(frozen=True)
class Impact:
    identity: str
    drive: Drive
    excluded: bool = False

    def drives(self):
        return (self.drive,)


def _work(vectors, dt, mass):
    _, n, f, t, v, w, after, spin = vectors
    n = n / np.linalg.norm(n)
    before = v @ n
    end = after @ n
    load = -f @ n
    net = -dt * (f @ (v + after) + t @ (w + spin)) / 2
    reduced = mass * SHELL_KG / (mass + SHELL_KG)
    normal = dt * load * (before + end) / 2
    kinetic = reduced * (before ** 2 - end ** 2) / 2
    require(np.isfinite([before, load, net, kinetic, normal]).all(),
            "invalid empirical contact")
    require(load >= 0, "tensile fill contact")
    return before, min(net, kinetic, normal)


def impact(point, model, groups, radius):
    a = groups[model.owners[point.shape0]]
    b = groups[model.owners[point.shape1]]
    require(a * b < 0, "expected fill against shell")
    index = max(a, b)
    fill = FILLS[index]
    mass = LOAD / len(fill.offsets)
    vectors = np.asarray(point.vectors, float)
    speed, work = _work(vectors, point.duration, mass)
    require(abs(speed) <= MAX_SPEED, "outside impact speed prior")
    if min(speed - MIN_SPEED, work) <= 0:
        return None
    if index == 1:
        return Drive("grain", work, speed, radius)
    return Drive("bead", work, speed, fill.radius)


def _level(point, first_group):
    sign = 1 if first_group < 0 else -1
    p, n, _, _, v = point.vectors[:5]
    return all((abs(p[2] - FLOOR) < .0005, sign * n[2] > .999,
                hypot(*n[:2]) < .001, hypot(*v) < .002))


def _growth(history, point):
    if len(history) < 2:
        return False
    start, slow, high = history[0]
    last, fast, low = history[-1]
    span = (last - start) * point.duration
    # Allow at least 20 um for fluctuations in the support point.
    drop = max(high - low, .00002)
    return all((last >= point.sequence - 1, span >= .19,
                fast > 1.25 * slow, fast**2 - slow**2 > 2 * 9.81 * drop))


class RollingHistory:
    def __init__(self):
        self.support = defaultdict(deque)

    def suspect(self, point, model, groups):
        a = model.owners[point.shape0]
        b = model.owners[point.shape1]
        if max(groups[a], groups[b]) != 2:
            return False
        history = self.support[min(a, b), max(a, b)]
        if _level(point, groups[a]):
            self._record(history, point)
            return False
        return all((abs(point.vectors[1][2]) < .01, _growth(history, point)))

    def _record(self, history, point):
        if history and history[-1][0] != point.sequence - 1:
            history.clear()
        speed = FILLS[2].radius * hypot(*point.vectors[5][:2])
        history.append((point.sequence, speed, point.vectors[0][2]))
        while (point.sequence - history[0][0]) * point.duration > .2:
            history.popleft()


def _stream(reference):
    if reference == DIAGNOSTIC:
        return DiagnosticStream
    return _archived_stream(reference)


def _archived_stream(reference):
    if reference == VERSION:
        return ShearStream
    return SandStream if reference == ROLLING else TinStream


class ImpactMixer(Mixer):
    def __init__(self, model, calibration):
        super().__init__(model, calibration)
        self.history = RollingHistory()
        if calibration.reference != LEGACY:
            stream = _stream(calibration.reference)
            self.channels[0].source = stream(
                calibration.references, calibration.target,
                [calibration.seed, 0], TIN,
            )

    def admit(self, point, measured):
        require(measured is None, "unexpected empirical measurement")
        require(self.stop < point.end_sample <= self.stop + WIDTH,
                "fill transfer outside control interval")
        drive = impact(point, self.model, self.groups,
                       self.calibration.grain_radius_m)
        excluded = self.calibration.reference == DIAGNOSTIC and (
            self.history.suspect(point, self.model, self.groups))
        if drive is not None:
            row = Impact(point.identity, drive, excluded)
            self.channels[0].schedule(point, row)
