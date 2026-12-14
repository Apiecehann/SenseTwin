"""Direct static and moving-microphone radiation-track primitives."""
from __future__ import annotations

from copy import copy

import numpy as np
import pytest

from retarded_reference import bisection_distance
from sensetwin.sensors.audio.pbr_engine.core.constants import (
    C_AIR, PI, RHO_AIR,
)
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics import (
    radiation_track, radiation_track_blocks,
)
from sensetwin.sensors.audio.pbr_engine.physics.bodies import BodyGeometrySpec
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    boundary_aperture as _boundary,
    drive_calibration as _drive,
)
BoundaryAperture = _boundary.BoundaryAperture
GroupedAperture = _drive.GroupedAperture
from sensetwin.sensors.audio.pbr_engine.physics.graph.element_wall import (
    WallAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.frame3d_aperture import (
    FrameAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.plate_rigid import (
    _Coordinates,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.rail import (
    _wall_basis,
    _wall_modes,
    _wall_stiffness,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation import (
    CircularPlateAperture,
    PlateAperture,
    PresetAperture,
    SurfaceAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation_track import (
    project_aperture,
    project_aperture_track,
)

_FREQUENCIES = np.array([180.0, 720.0])
_RECEIVER = np.array([0.23, -0.17, 0.94])


def _plate():
    return PlateAperture(
        (0.24, 0.16), [(1, 1, 180.0, 0.4), (1, 2, 720.0, 0.7)],
        lambda points, m, n: np.cos(PI * points[:, 0] / 0.24)
        * np.cos(m * n * PI * points[:, 1] / 0.16),
        sides=((0.0, 1.0), (-0.006, -0.8)),
        position=(0.1, 0.0, 0.2), normal=(0.0, 0.0, 1.0),
    )


def _aperture(kind):
    if kind == "plate":
        return _plate()
    if kind == "circular":
        return CircularPlateAperture(
            0.12, [(180.0, 0.4), (720.0, 0.7)],
            lambda index, ratio: (index + 1) * ratio,
            sides=((0.0, 1.0), (-0.006, -0.8)),
        )
    points = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0],
                       [0.0, 0.08, 0.0]])
    return SurfaceAperture(
        points, np.array([0.2, 0.3, 0.4]),
        [(180.0, 0.4), (720.0, 0.7)],
        lambda index, values: (index + 1) * (1.0 + values[:, 0]),
        sides=((0.0, 1.0), (-0.006, -0.8)),
    )


def _fixed(receiver):
    return lambda times: np.broadcast_to(receiver, times.shape + (3,))


def _circular_mode(aperture, receiver, index, mass, frequency):
    ratio, xx, yy, _, weight = aperture._grid
    shape = np.asarray([
        aperture.shape(index, float(value)) for value in ratio
    ])
    cells = np.outer(shape, np.ones(weight.shape[1]))
    k = 2.0 * PI * frequency / C_AIR
    total = 0.0j
    for z_m, side_weight in aperture.sides:
        distance = np.sqrt((xx - receiver[0]) ** 2
                           + (yy - receiver[1]) ** 2
                           + (z_m - receiver[2]) ** 2)
        kernel = np.exp(-1j * k * distance) / distance
        total += side_weight * np.sum(cells * weight * kernel)
    return 0.5 * RHO_AIR * frequency * total / np.sqrt(mass)


def _circular_expected(aperture, receiver):
    return np.asarray([
        [_circular_mode(aperture, receiver, index, mass, frequency)
         for index, (_, mass) in enumerate(aperture.rows)]
        for frequency in _FREQUENCIES
    ])


@pytest.mark.parametrize("kind", ["plate", "circular", "surface"])
@pytest.mark.parametrize("receiver", [_RECEIVER, np.array([0.0, 0.0, 1.0])])
def test_static_projection_matches_absolute_redirected_phase(kind, receiver):
    aperture = _aperture(kind)
    if kind == "circular":
        expected = _circular_expected(aperture, receiver)
    else:
        redirected = copy(aperture)
        redirected.receiver = receiver
        expected = np.asarray([
            redirected.gain_at(float(frequency))
            for frequency in _FREQUENCIES
        ])
        wave = 2.0*PI*_FREQUENCIES/C_AIR
        expected *= np.exp(-1j*wave)[:, None]
    actual = project_aperture(aperture, _FREQUENCIES, receiver)
    assert actual.shape == (len(_FREQUENCIES), 2)
    np.testing.assert_allclose(actual, expected, rtol=2.0e-13, atol=1.0e-14)


def _point_aperture():
    return SurfaceAperture(
        np.zeros((1, 3)), np.ones(1), [(200.0, 1.0)],
        lambda index, points: np.ones(len(points)),
    )


def test_static_projection_uses_microphone_distance_and_phase():
    aperture = _point_aperture()
    frequency = 200.0
    actual = project_aperture(aperture, [frequency], [2.0, 0.0, 0.0])[0, 0]
    k = 2.0 * PI * frequency / C_AIR
    expected = (0.5 * RHO_AIR * frequency
                * np.exp(-1j * k * 2.0) / 2.0)
    assert actual == pytest.approx(expected, rel=1.0e-14)
    near = project_aperture(aperture, [frequency], [1.0, 0.0, 0.0])[0, 0]
    assert abs(near) == pytest.approx(2.0 * abs(actual), rel=1.0e-14)


def test_track_samples_the_retarded_moving_receiver_per_node():
    aperture = _point_aperture()
    sample_rate, count, speed, initial = 8000.0, 12, 40.0, 1.0
    receivers = np.tile([initial, 0.0, 0.0], (count, 1))
    sample_times = np.arange(count) / sample_rate
    receivers[:, 0] = initial + speed * sample_times
    seen = []

    def moving(values):
        seen.append(values.shape)
        x = np.interp(values, sample_times,
                      initial + speed * sample_times)
        return np.stack((x, np.zeros_like(values),
                         np.zeros_like(values)), axis=-1)

    frequency = 200.0
    actual = project_aperture_track(
        aperture, [frequency], receivers, moving, sample_rate)
    assert seen == [(count,)]
    expected_distance = np.asarray([
        bisection_distance(lambda _time: np.zeros(3), moving, time, 0.0)
        for time in sample_times
    ])
    k = 2.0 * PI * frequency / C_AIR
    expected = (0.5 * RHO_AIR * frequency
                * np.exp(-1j * k * expected_distance) / expected_distance)
    assert actual.shape == (1, count, 1)
    np.testing.assert_allclose(actual[0, :, 0], expected, rtol=1.0e-13)


def test_track_chunking_preserves_the_direct_result(monkeypatch):
    points = np.column_stack((np.linspace(0.0, 0.4, 7), np.zeros(7),
                              np.zeros(7)))
    aperture = SurfaceAperture(
        points, np.linspace(0.1, 0.4, 7), [(200.0, 1.0), (500.0, 2.0)],
        lambda index, values: 1.0 + index * values[:, 0],
    )
    receivers = np.tile([1.0, 0.2, 0.5], (7, 1))
    expected = project_aperture_track(
        aperture, [200.0, 500.0], receivers, _fixed(receivers[0]), 1000.0)
    seen = []

    def sampled(times):
        seen.append(times.size)
        return _fixed(receivers[0])(times)

    monkeypatch.setattr(radiation_track_blocks, "_MAX_KERNEL_ELEMENTS", 8)
    monkeypatch.setattr(radiation_track_blocks, "_MAX_NODE_BLOCK", 2)
    actual = project_aperture_track(
        aperture, [200.0, 500.0], receivers, sampled, 1000.0)
    np.testing.assert_allclose(actual, expected, rtol=2.0e-14, atol=1.0e-14)
    assert max(seen) <= 8


def test_boundary_and_coordinate_wrappers_recurse():
    plate = _aperture("plate")
    receivers = np.tile(_RECEIVER, (3, 1))
    expected = project_aperture_track(
        plate, _FREQUENCIES, receivers, _fixed(_RECEIVER), 1000.0)
    boundary = BoundaryAperture(plate, plate)
    coordinates = _Coordinates([plate], plate)
    for wrapper in (boundary, coordinates):
        actual = project_aperture_track(
            wrapper, _FREQUENCIES, receivers, _fixed(_RECEIVER), 1000.0)
        np.testing.assert_allclose(actual, np.concatenate(
            (expected, expected), axis=-1), rtol=2.0e-14, atol=1.0e-14)


def test_grouped_wrapper_scatters_coherent_coordinates():
    plate = _aperture("plate")
    wrapper = GroupedAperture([([0, 2], plate)], 3)
    receivers = np.tile(_RECEIVER, (3, 1))
    local = project_aperture_track(
        plate, _FREQUENCIES, receivers, _fixed(_RECEIVER), 1000.0)
    actual = project_aperture_track(
        wrapper, _FREQUENCIES, receivers, _fixed(_RECEIVER), 1000.0)
    assert actual.shape == (2, 3, 3)
    np.testing.assert_allclose(actual[..., [0, 2]], local, rtol=2.0e-14)
    np.testing.assert_array_equal(actual[..., 1], 0.0)


def test_frame_wrapper_applies_inverse_and_redirects_surface():
    frame = object.__new__(FrameAperture)
    frame.surface = _aperture("plate")
    frame.inverse = np.array([[1.0, 2.0], [0.0, 1.0]])
    receivers = np.tile(_RECEIVER, (3, 1))
    local = project_aperture_track(
        frame.surface, _FREQUENCIES, receivers, _fixed(_RECEIVER), 1000.0)
    expected = np.einsum("ij,ftj->fti", frame.inverse, local)
    actual = frame.gain_track(
        _FREQUENCIES, receivers, _fixed(_RECEIVER), 1000.0)
    np.testing.assert_allclose(actual, expected, rtol=2.0e-14, atol=1.0e-14)
    redirected = frame.with_receiver(_RECEIVER)
    assert redirected is not None and redirected is not frame
    expected = np.asarray([
        redirected.gain_at(float(value)) for value in _FREQUENCIES
    ])
    expected *= np.exp(-1j*2.0*PI*_FREQUENCIES/C_AIR)[:, None]
    np.testing.assert_allclose(
        project_aperture(redirected, _FREQUENCIES, _RECEIVER),
        expected, rtol=2.0e-13)


def _wall():
    material = resolve_si_material("hardwood")
    geometry = BodyGeometrySpec(
        material.name, "fixed_wall", 0.05, (0.2, 0.3, 0.004), 0.004,
        "fixed_static",
    )
    basis = _wall_basis(geometry)
    stiffness, inertia, _, _ = _wall_stiffness(material, geometry, basis)
    frequencies, modes = _wall_modes(stiffness, inertia, basis.order)
    return WallAperture(geometry, basis, frequencies[:2], modes[:, :2])


def test_wall_projection_uses_absolute_listener_phase():
    wall = _wall()
    expected = np.asarray([
        wall.with_receiver(_RECEIVER).gain_at(float(value))
        for value in _FREQUENCIES
    ])
    expected *= np.exp(-1j*2.0*PI*_FREQUENCIES/C_AIR)[:, None]
    actual = project_aperture(wall, _FREQUENCIES, _RECEIVER)
    np.testing.assert_allclose(actual, expected, rtol=2.0e-13, atol=1.0e-14)
    receivers = np.tile(_RECEIVER, (4, 1))
    track = wall.gain_track(
        _FREQUENCIES, receivers, _fixed(_RECEIVER), 1000.0)
    assert track.shape == (2, 4, 2)
    np.testing.assert_allclose(track, np.broadcast_to(actual[:, None],
                                                     track.shape))


def test_fixed_preset_is_rejected_in_spatial_mode():
    preset = PresetAperture([200.0], [1.0 + 2.0j])
    with pytest.raises(ValueError, match="PresetAperture"):
        project_aperture(preset, [200.0], _RECEIVER)
    with pytest.raises(ValueError, match="PresetAperture"):
        project_aperture_track(
            preset, [200.0], _RECEIVER[None], _fixed(_RECEIVER), 1000.0)


def test_unknown_wrapper_is_rejected_without_fallback():
    class UnknownAperture:
        def gain_at(self, frequency_hz):
            return np.ones(1)

    with pytest.raises(ValueError, match="UnknownAperture"):
        project_aperture(UnknownAperture(), [200.0], _RECEIVER)
