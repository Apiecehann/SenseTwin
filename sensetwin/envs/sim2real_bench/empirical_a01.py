"""Opt-in A01 continuous flow with uncalibrated acoustic priors."""

from math import ceil

import numpy as np

from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR, SR
from sensetwin.sensors.audio.pbr_engine.render.pour_jet import JET

from .aud01_adapter import LiquidCalibration
from .aud01_archive import Model
from .aud01_jet import Arrivals
from .collector_audio_scene import MIC

SUPPORT = .07


def factory(ctx):
    center = ctx.continuum_water.cup + np.array([0., 0., .060])
    distance = np.linalg.norm(center - MIC)
    delay = ceil((distance + SUPPORT) * SR / C_AIR)
    response = (0.,) * delay + (float(1 / distance),)
    model = Model(
        "aud_01_blind_pouring", JET, "empirical-free-field", MIC,
        tuple(center.tolist()), SUPPORT, response, (), 42,
    )
    return LiquidCalibration(model, Arrivals())
