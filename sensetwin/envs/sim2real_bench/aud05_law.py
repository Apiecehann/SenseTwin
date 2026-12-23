"""A05 discrete pitch, geared shaft and loaded opening equilibrium."""

from math import hypot, pi, sin, sqrt

import numpy as np
from scipy.optimize import minimize_scalar

from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR, SR

from sensetwin.sensors.audio.pbr_engine.physics.graph.instrument import (
    StringElement,
)

STRING_X = .015
SCALE = hypot(.337, .16 * STRING_X)
RADIUS = .00033
POST = .003
AREA = pi * RADIUS**2
LINE_DENSITY = 1140 * AREA
AXIAL = 2.6e9 * AREA
BENDING = AXIAL * RADIUS**2 / 4
TENSION_PER_RAD = AXIAL * (POST + RADIUS) / (14 * SCALE)
SPANS = 13
K = 2 * SPANS * sin(pi / (2 * SPANS)) / SCALE


def active(preload_n):
    return StringElement(
        "A", SCALE, LINE_DENSITY, preload_n, AXIAL, BENDING,
        decay_per_s=2.3, spans=SPANS, relaxation_s=6e-7,
    )


def tension(hz):
    value = LINE_DENSITY * (2 * pi * hz / K)**2 - BENDING * K**2
    if not (hz > 0 and 0 < value < np.inf):
        raise ValueError("unattainable string frequency")
    return value


def pitch(preload, radians):
    load = preload + radians * TENSION_PER_RAD
    if not 0 < load < np.inf:
        raise ValueError("slack or invalid string")
    return K * sqrt((load + BENDING * K**2) / LINE_DENSITY) / (2 * pi)


def correction(hz, target):
    return (tension(target) - tension(hz)) / TENSION_PER_RAD


def initial(ctx):
    return tension(ctx.target_hz * 2 ** (ctx.initial_cents / 1200))


def opening(ctx):
    q = ctx.scene["ukulele"].data.joint_pos.torch[0, 0].item()
    hz = pitch(initial(ctx), q - getattr(ctx, "shaft_zero", 0.))
    return calibrate(hz)


def calibrate(hz):
    from .empirical_a05 import settled

    nominal = tension(hz)
    model = settled(nominal)
    measured = _probe(model, hz)
    return 2 * nominal - tension(measured)


def _probe(model, hz):
    start = np.array([0., -.0024, .00065])
    end = start + [0., .0048, 0.]
    sweep = np.linspace(start, end, 1001)[1:]
    tips = np.vstack([sweep, np.tile(end, (11200, 1))])
    recorder = model.recorder(start)
    block = recorder.render(0, np.zeros((len(tips), 1)), tips)
    delay = model.distances_m.item() / C_AIR
    lo = len(sweep) + round(SR * (.03 + delay))
    signal = block.pressure_pa[lo:lo + SR // 5, 0]
    window = signal * np.hanning(len(signal))
    phase = -2j * pi * np.arange(len(signal)) / SR

    def residual(f):
        return -abs(window @ np.exp(phase * f))

    peak = minimize_scalar(residual, bounds=(hz - 4, hz + 4),
                           method="bounded")
    if not (peak.fun < 0 and abs(peak.x - hz) < 3.99):
        raise ValueError("ambiguous A05 calibration")
    return peak.x
