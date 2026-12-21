"""Project a single local roughness realization through the Bench response."""

from math import sqrt

import numpy as np
from scipy.signal import fftconvolve, sosfilt

from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.render.kernels.modes import (
    current_listener, listener_anchor,
)
from sensetwin.sensors.audio.pbr_engine.render.slide.mixin import (
    _body, _texture_filter,
)
from sensetwin.sensors.audio.pbr_engine.render.slide.reuse import (
    modal_response,
)
from sensetwin.sensors.audio.pbr_engine.render.surface_field import (
    ContactPath, SurfacePath, profiles,
)

from .audio_solver import specimen
from .collector_audio_strike import propagate


def measured(row):
    return bool(getattr(row, "surfaces", ())
                or getattr(row, "source", None) == "solver")


def _face(data):
    values = dict(data, material=resolve_si_material(data["material"]))
    return SurfacePath(**values)


def _paths(rows, interval, size):
    for row in rows:
        span, count = interval(row, size)
        radius = specimen(row.pair_id).radius_m
        for point in row.surfaces:
            yield _path(point, radius, span, count)


def _path(point, radius, span, count):
    skip = int(point["delay_s"] * SR)
    span = slice(span.start + skip, span.stop)
    a, b = (_advance(face, skip, count) for face in point["faces"])
    count -= skip
    path = ContactPath(count, point["world"], point["load"], radius, a, b)
    power = sum(point["work"]) * SR / count
    return path, span, sqrt(power)


def _advance(face, skip, count):
    if not skip:
        return _face(face)
    start = np.asarray(face["before"])
    delta = np.subtract(face["after"], start) * (skip / count)
    moved = (start + .5 * delta) * (skip / SR)
    return _face(dict(face, before=start + delta,
                      anchor=face["anchor"] + moved))


def excitation(batch, obs, rows, interval):
    """Resolve each point before summing, with zero drive on the tail."""
    paths = tuple(_paths(rows, interval, obs.n_samples))
    weights = profiles(batch, [p[0] for p in paths], obs.seed)
    field = np.zeros(obs.n_samples)
    for (_, span, amplitude), profile in zip(paths, weights, strict=True):
        size = field[span].size
        field[span] += amplitude * (profile[:size] - 1.)
    return field


def response(obs, plan, field):
    """Drive both linear response branches once, then propagate their sum."""
    filters = _texture_filter(plan)
    direct = sosfilt(filters, field)
    modes = sosfilt(filters, modal_response(_body, plan, field))
    source = (sqrt(1 - plan.structural_share) * direct
              + sqrt(plan.structural_share) * modes)
    strength = plan.pressure_per_sqrt_w * source
    receiver = current_listener()
    if receiver is None:
        return strength
    return propagate(strength, listener_anchor(obs, "support"), receiver)


def kernel(obs, plan):
    unit = np.zeros(obs.n_samples)
    unit[0] = 1.
    return response(obs, plan, unit)


def convolve(obs, impulse):
    field = obs._bench_excitation[:obs._stream_core_count]
    active = np.flatnonzero(field)
    out = np.zeros(obs.n_samples, dtype=np.float32)
    if active.size:
        first, stop = active[0], active[-1] + 1
        delay = np.argmax(impulse != 0)
        start = first + delay
        _apply(out, start, field[first:stop], impulse[delay:], len(field))
    if not np.isfinite(out).all():
        raise ValueError("nonfinite Bench surface response")
    return out


def _apply(out, start, field, impulse, stop):
    if start >= len(out):
        return
    # FFT roundoff from a later sample must not affect the current core.
    tail = fftconvolve(field, impulse)
    core = stop - start
    if core > 0:
        tail[:core] = np.convolve(field, impulse[:core])[:core]
    count = min(len(tail), len(out) - start)
    out[start:start + count] = tail[:count]
