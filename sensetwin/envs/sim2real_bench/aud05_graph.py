"""Bind the A05 asset and its unmeasured material estimates."""

from functools import lru_cache

import numpy as np

from sensetwin.sensors.audio.pbr_engine.physics.graph.soundbox import (
    reduce_box,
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
def soundbox(degree=7, cutoff_hz=1800):
    box = geometry()
    length = box.top + 1.7 * box.radius
    return reduce_box(box, degree=degree, cutoff_hz=cutoff_hz,
                      vent_length=length, vent_decay=35.)


@lru_cache(None)
def radiator():
    outline = polar_body()
    edge = np.roll(outline, -1, axis=0)
    x, y = outline.T
    area = (x * edge[:, 1] - y * edge[:, 0]) / 2
    center = area @ (outline + edge) / (3 * area.sum())
    # The asset is rotated by pi about vertical in the installed pose.
    return ORIGIN + np.r_[-center, TOP], np.sqrt(area.sum() / np.pi)
