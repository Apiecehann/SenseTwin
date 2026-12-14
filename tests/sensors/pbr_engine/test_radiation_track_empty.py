"""Empty-frequency radiation projection regressions."""
from __future__ import annotations

import numpy as np

from test_radiation_track import _RECEIVER, _fixed, _wall
from sensetwin.sensors.audio.pbr_engine.physics.radiation_track import (
    project_aperture_track,
)


def test_empty_wall_frequency_projection_with_effective_modes():
    wall = _wall()
    receivers = np.tile(_RECEIVER, (3, 1))
    actual = project_aperture_track(
        wall, np.empty(0), receivers, _fixed(_RECEIVER), 1000.0,
        effective_modes=np.empty((0, 2)))
    assert actual.shape == (0, 3)
    assert actual.dtype == np.complex128
