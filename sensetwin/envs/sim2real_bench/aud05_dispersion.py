"""A05 nominal continuous tuning for the installed speaking length."""

from math import pi, sqrt

import numpy as np

from .aud05_law import BENDING, LINE_DENSITY, SCALE, TENSION_PER_RAD

K = pi/SCALE


def tension(hz):
    load = LINE_DENSITY*(2*pi*hz/K)**2-BENDING*K**2
    if not (hz > 0 and 0 < load < np.inf):
        raise ValueError("unattainable string frequency")
    return load


def pitch(preload, radians):
    load = preload+radians*TENSION_PER_RAD
    if not 0 < load < np.inf:
        raise ValueError("slack or invalid string")
    return K*sqrt((load+BENDING*K**2)/LINE_DENSITY)/(2*pi)


def correction(hz, target):
    return (tension(target)-tension(hz))/TENSION_PER_RAD


def initial(ctx):
    return tension(ctx.target_hz*2**(ctx.initial_cents/1200))


def preload(tuning):
    target, cents, zero, measured = tuning
    start = tension(target*2**(cents/1200))
    load = start+(measured-zero)*TENSION_PER_RAD
    pitch(load, 0.)
    return load
