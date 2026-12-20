"""Uncalibrated A05 preview using the task's installed A string."""

import math

import numpy as np

from sensetwin.sensors.audio.pbr_engine.physics.cavity_modes import (
    CavityState,
    Rectangle,
    box_modes,
)
from sensetwin.sensors.audio.pbr_engine.physics.exterior import piston

from .aud05_instrument import TOP
from .aud05_sensing import LINE_DENSITY, ORIGIN, SCALE, TENSION_PER_RAD
from .aud05_strings import Body, Instrument, Load, LossSource, Pick, String
from .collector_audio_scene import MIC

REFERENCE = "empirical A05 v1, uncalibrated single string and dry plate"


def _string(ctx):
    angle = ctx.scene["ukulele"].data.joint_pos.torch[0, 0].item()
    initial = ctx.target_hz * 2 ** (ctx.initial_cents / 1200)
    tension = (2 * SCALE * initial) ** 2 * LINE_DENSITY
    radius = 0.00043
    rigidity = 4.6e9 * math.pi * radius**2
    return String(
        SCALE,
        LINE_DENSITY,
        tension + angle * TENSION_PER_RAD,
        rigidity,
        rigidity * radius**2 / 4,
        decay_per_s=2.5,
        spans=13,
        bridge=np.array([[0.1], [0.8], [3.0]]),
    )


def instrument(ctx):
    """Build independent loads with no stored energy for each attempt."""
    center = ORIGIN + [0, 0.16, TOP]
    paths = np.array([[np.linalg.norm(center - MIC)]])
    patch = Rectangle("wall", (0, 0, 0), (0.1, 0.1, 0))
    modes = box_modes((0.25, 0.14, 0.05), 1500, [patch])
    trace = np.array([[3.0]])
    disk = piston(
        np.linspace(150, 1500, 32), 0.1 / math.sqrt(math.pi), paths[:, 0]
    )
    # Node 9/13 lies over the hole. Approximate the 2 mm thick blade
    # with a rounded edge plus the installed string radius.
    return Instrument(
        REFERENCE,
        TENSION_PER_RAD,
        Body(np.array([2 * math.pi * 310]), np.array([30.0])),
        (_string(ctx),),
        Pick(0, 9, 0.00143, 800.0, 0.18, 0.04),
        (Load(CavityState(modes), -trace),),
        disk,
        (LossSource("structural", REFERENCE, False),),
        trace,
        paths,
    )
