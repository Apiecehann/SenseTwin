"""Opt-in A03 normal impacts. All acoustic priors await calibration."""

from dataclasses import dataclass
from math import ceil, dist

import numpy as np

from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR
from sensetwin.sensors.audio.pbr_engine.render.particle_calibration import (
    Drive, Mark, Reference, require,
)

from sensetwin.sensors.audio.pbr_engine.render.tin_shell import (
    SandStream, ShearStream, Tin, TinStream,
)

from .aud03_acoustics import Calibration, Mixer, Response
from .aud03_fill import FILLS, FLOOR, HEIGHT, LID, LOAD, RADIUS
from .strict_recording import MIC, SR, WIDTH


LEGACY = "empirical:a03:normal:v1"
SHOWERS = "empirical:a03:tin:v2"
ROLLING = "empirical:a03:tin:v3"
VERSION = "empirical:a03:tin:v4"
EMPIRICAL = (LEGACY, SHOWERS, ROLLING, VERSION)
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


@dataclass(frozen=True)
class Impact:
    identity: str
    drive: Drive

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


def _stream(reference):
    if reference == VERSION:
        return ShearStream
    return SandStream if reference == ROLLING else TinStream


class ImpactMixer(Mixer):
    def __init__(self, model, calibration):
        super().__init__(model, calibration)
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
        if drive is not None:
            row = Impact(point.identity, drive)
            self.channels[0].schedule(point, row)
