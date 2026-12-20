"""Opt-in A01 floor impacts with uncalibrated acoustic priors."""

from math import ceil

import numpy as np

from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR, SR
from sensetwin.sensors.audio.pbr_engine.render.particle_calibration import (
    Mark, Reference,
)
from sensetwin.sensors.audio.pbr_engine.render.particle_sources import Drive
from sensetwin.sensors.audio.pbr_engine.render.pour_stream import PRIOR

from .aud01_adapter import LiquidCalibration
from .aud01_archive import Model
from .aud01_boundary import SPACING
from .aud01_windows import Batch, Measurement
from .collector_audio_scene import MIC

SUPPORT = .04


def _reference(speed, hz):
    # One packet per resolved interval, 1 ppm nominal acoustic yield.
    drive = Drive("wall", 1e-8, speed, 0.)
    return Reference(PRIOR, drive, 1e-14, (Mark(hz, 384),))


def factory(ctx):
    center = ctx.continuum_water.cup + np.array([0., 0., .008])
    distance = np.linalg.norm(center - MIC)
    delay = ceil((distance + SUPPORT) * SR / C_AIR)
    response = (0.,) * delay + (float(1 / distance),)
    refs = (_reference(.01, 600.), _reference(4., 1500.))
    model = Model(
        "aud_01_blind_pouring", PRIOR, "empirical-free-field", MIC,
        tuple(center.tolist()), SUPPORT, response, refs, 42,
    )
    return LiquidCalibration(model, measure)


def _floor(frame, ids):
    delta = frame.corrections_cm.numpy()[:, ids, 2]
    peak = np.argmax(delta, axis=0)
    load = delta[peak, np.arange(len(ids))]
    point = frame.candidates_cm.numpy()[peak, ids].astype(float)
    local = point - np.array(frame.fixed_cup_cm)
    kettle = point - np.array(frame.after.kettle_cm.p)
    height = local[:, 2] + load
    valid = (
        (load > .0001)
        & (np.abs(height - .8 - SPACING / 2) < .00001)
        & (np.linalg.norm(local[:, :2], axis=1) < 3.)
        & (np.linalg.norm(kettle, axis=1) > 11.51)
    )
    return np.where(valid, load, 0.) / 100


def _strongest(frame, ids):
    before = frame.before.v_cm_s.numpy()[ids].astype(float) / 100
    after = frame.after.v_cm_s.numpy()[ids].astype(float) / 100
    loss = .5 * frame.mass_kg * np.sum(before**2 - after**2, axis=1)
    speed = -.5 * (before[:, 2] + after[:, 2])
    impulse = .25 * frame.mass_kg * _floor(frame, ids) / frame.dt_s
    work = impulse * speed
    valid = (speed > .01) & (speed < 4.) & (work <= loss)
    weights = np.where(valid, work, 0.)
    i = weights.argmax()
    if weights[i] <= 0.:
        return ()
    return (Measurement(
        int(ids[i]), "cup", (0., 0., 1.),
        (0., 0., float(impulse[i])), float(loss[i]),
    ),)


def measure(frame):
    inside = frame.before.region.numpy() == 2
    approaching = frame.before.v_cm_s.numpy()[:, 2] < -6.
    ids = np.flatnonzero(inside & approaching)
    rows = _strongest(frame, ids) if len(ids) else ()
    return Batch(frame.start_s, frame.dt_s, rows)
