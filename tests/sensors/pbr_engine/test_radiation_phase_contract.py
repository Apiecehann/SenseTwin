"""Absolute listener phase is distinct from the one-metre reference phase."""
from __future__ import annotations

from copy import copy

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR, PI, RHO_AIR
from sensetwin.sensors.audio.pbr_engine.physics.radiation import (
    SurfaceAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation_track import (
    project_aperture,
    project_aperture_track,
)


def _point_aperture():
    return SurfaceAperture(
        np.zeros((1, 3)), np.ones(1), [(1000.0, 1.0)],
        lambda index, points: np.ones(len(points)),
    )


def _fixed(receiver):
    return lambda times: np.broadcast_to(receiver, times.shape+(3,))


def test_listener_gain_uses_absolute_phase_at_two_metres():
    frequency = 1000.0
    receiver = np.array([2.0, 0.0, 0.0])
    actual = project_aperture(_point_aperture(), [frequency], receiver)[0, 0]
    wave = 2.0*PI*frequency/C_AIR
    expected = (0.5*RHO_AIR*frequency
                * np.exp(-1j*wave*2.0)/2.0)
    assert actual == pytest.approx(expected, rel=1.0e-14)


def test_one_metre_listener_keeps_the_reference_amplitude_and_phase_offset():
    frequency = 1000.0
    aperture = _point_aperture()
    receiver = np.array([1.0, 0.0, 0.0])
    redirected = copy(aperture)
    redirected.receiver = receiver
    reference = redirected.gain_at(frequency)[0]
    listener = project_aperture(aperture, [frequency], receiver)[0, 0]
    wave = 2.0*PI*frequency/C_AIR
    assert abs(listener) == pytest.approx(abs(reference), rel=1.0e-14)
    assert listener == pytest.approx(reference*np.exp(-1j*wave), rel=1.0e-14)


def test_listener_is_reference_rotated_by_absolute_propagation_phase():
    frequency = 1000.0
    aperture = _point_aperture()
    receiver = np.array([2.0, 0.0, 0.0])
    redirected = copy(aperture)
    redirected.receiver = receiver
    reference = redirected.gain_at(frequency)[0]
    listener = project_aperture(aperture, [frequency], receiver)[0, 0]
    wave = 2.0*PI*frequency/C_AIR
    assert listener == pytest.approx(reference*np.exp(-1j*wave), rel=1.0e-14)


def test_static_and_tracked_listener_phase_are_identical():
    frequency = 1000.0
    receiver = np.array([2.0, 0.0, 0.0])
    aperture = _point_aperture()
    static = project_aperture(aperture, [frequency], receiver)
    receivers = np.tile(receiver, (8, 1))
    tracked = project_aperture_track(
        aperture, [frequency], receivers, _fixed(receiver), 48000.0)
    np.testing.assert_allclose(
        tracked[:, :, 0], np.broadcast_to(static[:, 0], (1, 8)),
        rtol=1.0e-14,
    )


def test_modal_and_direct_interference_uses_absolute_listener_phase():
    frequency = 1000.0
    receiver = np.array([2.0, 0.0, 0.0])
    aperture = _point_aperture()
    modal = project_aperture(aperture, [frequency], receiver)[0, 0]
    wave = 2.0*PI*frequency/C_AIR
    direct = 0.5*RHO_AIR*frequency*np.exp(-1j*wave*2.0)/2.0
    expected = modal+direct
    redirected = copy(aperture)
    redirected.receiver = receiver
    wrong = redirected.gain_at(frequency)[0]+direct
    assert expected != pytest.approx(wrong, rel=1.0e-3)
    assert abs(expected) > abs(wrong)
