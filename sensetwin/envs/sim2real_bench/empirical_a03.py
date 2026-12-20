"""Opt-in A03 normal impacts. All acoustic priors await calibration."""

from dataclasses import dataclass
from math import ceil, dist

import numpy as np

from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR
from sensetwin.sensors.audio.pbr_engine.render.particle_calibration import (
    Drive, Mark, Reference, require,
)

from .aud03_acoustics import Calibration, Mixer, Response
from .aud03_fill import FILLS, LOAD
from .strict_recording import MIC, SR, WIDTH


VERSION = "empirical:a03:normal:v1"
GRAIN = .00025
SHELL_KG = .060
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
    grain = _priors("grain", GRAIN, 2e-6, 1e-5,
                    (Mark(4800, 48), Mark(7100, 36)))
    bead = _priors("bead", FILLS[2].radius, .002, 5e-5,
                   (Mark(1900, 288), Mark(3150, 192)))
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


class ImpactMixer(Mixer):
    def admit(self, point, measured):
        require(measured is None, "unexpected empirical measurement")
        require(self.stop < point.end_sample <= self.stop + WIDTH,
                "fill transfer outside control interval")
        drive = impact(point, self.model, self.groups,
                       self.calibration.grain_radius_m)
        if drive is not None:
            row = Impact(point.identity, drive)
            self.channels[0].schedule(point, row)
