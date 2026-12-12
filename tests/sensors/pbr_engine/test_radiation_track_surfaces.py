"""Surface extraction exports and silent rigid-coordinate projections."""
from __future__ import annotations

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics import (
    radiation_surfaces,
    radiation_track,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.plate_rigid import (
    _Coordinates,
    _SilentAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation import (
    SurfaceAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation_track import (
    project_aperture,
    project_aperture_track,
)

_FREQUENCIES = np.asarray([180.0, 720.0])
_RECEIVER = np.asarray([0.23, -0.17, 0.94])


@pytest.mark.parametrize("name", [
    "_Surface", "_plate_modes", "_plate_surface", "_circular_modes",
    "_circular_surface", "_surface_modes", "_surface", "_wall_surface",
    "_wall_surfaces", "_surfaces",
])
def test_surface_builders_remain_exported_from_radiation_track(name):
    assert getattr(radiation_track, name) is getattr(radiation_surfaces, name)


def _point_aperture():
    return SurfaceAperture(
        np.zeros((1, 3)), np.ones(1), [(200.0, 1.0)],
        lambda index, points: np.ones(len(points)),
    )


def _unexpected_sample(times):
    pytest.fail("a silent aperture must not evaluate receiver motion")


@pytest.mark.parametrize("frequency_count", [0, 2])
@pytest.mark.parametrize("sample_count", [0, 3])
def test_silent_track_projection_is_zero_including_empty_inputs(
        frequency_count, sample_count):
    frequencies = _FREQUENCIES[:frequency_count]
    receivers = np.tile(_RECEIVER, (sample_count, 1))
    actual = project_aperture_track(
        _SilentAperture(), frequencies, receivers, _unexpected_sample, 1000.0)
    assert actual.shape == (frequency_count, sample_count, 1)
    np.testing.assert_array_equal(actual, 0.0)


@pytest.mark.parametrize("frequencies", [[], _FREQUENCIES])
def test_silent_static_projection_is_zero_including_empty_inputs(frequencies):
    actual = project_aperture(_SilentAperture(), frequencies, _RECEIVER)
    assert actual.shape == (len(frequencies), 1)
    np.testing.assert_array_equal(actual, 0.0)


def test_coordinate_wrapper_keeps_silent_slots_among_real_surfaces():
    aperture = _Coordinates([_point_aperture(), _SilentAperture()],
                            _point_aperture())
    frequencies = np.asarray([200.0])
    receivers = np.tile(_RECEIVER, (3, 1))
    live = project_aperture_track(
        _point_aperture(), frequencies, receivers,
        lambda times: np.broadcast_to(_RECEIVER, times.shape + (3,)),
        1000.0)
    actual = project_aperture_track(
        aperture, frequencies, receivers,
        lambda times: np.broadcast_to(_RECEIVER, times.shape + (3,)),
        1000.0)
    expected = np.concatenate((live, np.zeros_like(live), live), axis=-1)
    np.testing.assert_array_equal(actual, expected)
