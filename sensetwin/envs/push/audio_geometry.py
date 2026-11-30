"""Matched wooden pushing block, in metres (tasks section 21)."""

from sensetwin.envs.audio_physical.tap_geometry import bevelled_box, mass_properties

SIZE = (0.06, 0.06, 0.04)
DENSITY = 650.0
BEVEL = 0.001


def block_geometry():
    mesh = bevelled_box(SIZE, BEVEL)
    return mesh, mass_properties(*mesh, DENSITY)
