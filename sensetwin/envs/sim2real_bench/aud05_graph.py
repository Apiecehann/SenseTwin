"""Bind the A05 asset and its unmeasured material estimates."""

from functools import lru_cache

import numpy as np

from sensetwin.sensors.audio.pbr_engine.physics.graph.soundbox import (
    reduce_box,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.soundbox_domain import (
    installed, refine, structure,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.soundbox_ritz import (
    BridgeMass, Soundbox, Wood,
)

from .aud05_body import (
    BACK, HOLE_RADIUS, HOLE_Y, SOUNDBOARD, TOP, WALL, polar_body,
)
from .aud05_neck import BRIDGE, SADDLE
from .aud05_sensing import ORIGIN, speaking_segment


def _above_midplane(position):
    x, y, z = position
    return x, y, z - TOP + SOUNDBOARD / 2


def geometry():
    _, saddle = speaking_segment()
    masses = (
        BridgeMass(_above_midplane(BRIDGE[0]), BRIDGE[1], 850),
        BridgeMass(_above_midplane(SADDLE[0]), SADDLE[1], 1400),
    )
    return Soundbox(
        polar_body(), (0., HOLE_Y), HOLE_RADIUS, SOUNDBOARD, BACK,
        TOP - SOUNDBOARD - BACK, WALL, 100e6, 1e6,
        Wood(560, 6e9, .3, .035), masses, _above_midplane(saddle),
    )


@lru_cache(None)
def reference_soundbox(cells=48, cutoff_hz=1800):
    box = geometry()
    length = box.top + 1.7 * box.radius
    return reduce_box(box, cells=cells, cutoff_hz=cutoff_hz,
                      vent_length=length, vent_decay=35.)


def _axis(low, high, spacing):
    count = int(np.ceil((high-low)/spacing))
    return np.linspace(low, high, count+1)


def _axes(box, spacing, margin):
    if not 0 < spacing <= box.radius or not margin >= spacing:
        raise ValueError("resolve hole and exterior with positive spacing")
    xy = ORIGIN[:2] - box.outline
    low = xy.min(0)-margin
    high = xy.max(0)+margin
    x, y = [_axis(a, b, spacing) for a, b in zip(low, high)]
    mid = _axis(BACK, BACK+box.depth, spacing)
    left = _axis(BACK-margin, BACK, spacing)
    right = _axis(mid[-1], mid[-1]+margin, spacing)
    return x, y, np.r_[left[:-1], mid, right[1:]]


def _install(box, body, axes, spacing, margin, radiating):
    if axes is None:
        axes = _axes(box, spacing, margin)
    base = ORIGIN + [0., 0., BACK]
    return installed(box, body, axes, base, (-1, -1, 1), radiating)


def continuous_box(*, cells, axes=None, spacing=.025, margin=.06,
                   radiating=True, reference_hz=440.):
    box = geometry()
    body = structure(box, cells, reference_hz)
    return _install(box, body, axes, spacing, margin, radiating)


def adaptive_box(*, tolerance, rates, cells, limit, axes=None,
                 spacing=.025, margin=.06, radiating=True,
                 reference_hz=440.):
    box = geometry()
    body, history = refine(box, cells, limit, tolerance, rates, reference_hz)
    return _install(box, body, axes, spacing, margin, radiating), history


@lru_cache(None)
def radiator():
    outline = polar_body()
    edge = np.roll(outline, -1, axis=0)
    x, y = outline.T
    area = (x * edge[:, 1] - y * edge[:, 0]) / 2
    center = area @ (outline + edge) / (3 * area.sum())
    # The asset is rotated by pi about vertical in the installed pose.
    return ORIGIN + np.r_[-center, TOP], np.sqrt(area.sum() / np.pi)
