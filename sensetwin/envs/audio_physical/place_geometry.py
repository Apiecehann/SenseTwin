"""Closed placement meshes in metres and nominal densities (tasks section 19)."""

import numpy as np

from sensetwin.envs.audio_physical.tap_geometry import bevelled_box, closed_hull

CUBE_SIZE = 0.060
CUBE_DENSITY = 650.0
DISC_RADIUS = 0.0594
DISC_HEIGHT = 0.008
DISC_DENSITY = 2500.0
DISC_BEVEL = 0.0005


def cube_mesh():
    return bevelled_box((CUBE_SIZE,) * 3, 0.001)


def disc_mesh(segments=96):
    angle = np.arange(segments) * 2 * np.pi / segments
    rings = ((DISC_RADIUS - DISC_BEVEL, -0.004), (DISC_RADIUS, -0.004 + DISC_BEVEL),
             (DISC_RADIUS, 0.004 - DISC_BEVEL), (DISC_RADIUS - DISC_BEVEL, 0.004))
    return closed_hull([(r * np.cos(t), r * np.sin(t), z) for r, z in rings for t in angle])
