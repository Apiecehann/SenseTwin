"""Analytic checks for the curved-surface radiation apertures.

A wall or a bowl radiates from a curved surface, so its aperture is pinned
against an independent midpoint quadrature over that surface instead of a
stored baseline. The receiver direction matters here: every ring mode
cancels exactly on an axisymmetric body's axis.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import (
    AIR_IMPEDANCE,
    C_AIR,
    PI,
    RHO_AIR,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    bowl_scene,
    compile_assembly,
    vessel_scene,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation import (
    SurfaceAperture,
    cylinder_surface,
    spherical_cap_surface,
)

_DENSE_THETA = 720
_DENSE_SPAN = 160


def _cylinder_points(radius, height):
    theta = 2.0 * PI * (np.arange(_DENSE_THETA) + 0.5) / _DENSE_THETA
    z = height * (np.arange(_DENSE_SPAN) + 0.5) / _DENSE_SPAN
    tt, zz = np.meshgrid(theta, z, indexing="ij")
    points = np.column_stack((
        (radius * np.cos(tt)).ravel(),
        (radius * np.sin(tt)).ravel(),
        zz.ravel(),
    ))
    area = 2.0 * PI * radius * height / (_DENSE_THETA * _DENSE_SPAN)
    return points, np.full(points.shape[0], area)


def _cap_points(radius, height):
    cap = (radius ** 2 + height ** 2) / (2.0 * height)
    lip = 2.0 * math.atan(height / radius)
    theta = 2.0 * PI * (np.arange(_DENSE_THETA) + 0.5) / _DENSE_THETA
    phi = lip * (np.arange(_DENSE_SPAN) + 0.5) / _DENSE_SPAN
    tt, pp = np.meshgrid(theta, phi, indexing="ij")
    points = np.column_stack((
        (cap * np.sin(pp) * np.cos(tt)).ravel(),
        (cap * np.sin(pp) * np.sin(tt)).ravel(),
        (cap * (1.0 - np.cos(pp))).ravel(),
    ))
    area = (2.0 * PI * cap ** 2 * (1.0 - math.cos(lip))
            / (_DENSE_THETA * _DENSE_SPAN))
    return points, np.full(points.shape[0], area)


def _rayleigh(points, weights, values, frequency_hz, receiver):
    offset = points - np.asarray(receiver, dtype=float)
    distance = np.sqrt(np.sum(offset * offset, axis=1))
    k = 2.0 * PI * frequency_hz / C_AIR
    kernel = np.exp(-1j * k * (distance - 1.0)) / distance
    return 0.5 * RHO_AIR * frequency_hz * np.sum(values * kernel * weights)


def _ring(points, order):
    return np.cos(order * np.arctan2(points[:, 1], points[:, 0]))


def _cylindrical(order, axial, height):
    def shape(index, points):
        values = _ring(points, order)
        if axial:
            z = np.clip(points[:, 2] / height, 0.0, 1.0)
            values = values * np.sin(PI * z)
        return values
    return shape


def test_a_wall_aperture_matches_a_dense_quadrature():
    radius, height, mass = 0.08, 0.12, 0.06
    receiver = (1.0, 0.0, 0.5 * height)
    rows = [(400.0, mass), (2000.0, mass)]
    nodes, weights = cylinder_surface(radius, height, 2000.0)
    aperture = SurfaceAperture(
        nodes, weights, rows, _cylindrical(3, False, height),
        receiver=receiver,
    )
    points, cell = _cylinder_points(radius, height)
    for index, (frequency, _) in enumerate(rows):
        shape = _cylindrical(3, False, height)
        expected = _rayleigh(
            points, cell, shape(index, points), frequency, receiver
        )
        assert aperture.gain_at(frequency)[index] == pytest.approx(
            expected / math.sqrt(mass), rel=2.0e-2, abs=1.0e-12
        )


def test_a_wall_longitudinal_family_matches_a_dense_quadrature():
    radius, height, mass = 0.08, 0.12, 0.06
    receiver = (1.0, 0.0, 0.5 * height)
    frequency = 1500.0
    nodes, weights = cylinder_surface(radius, height, frequency)
    aperture = SurfaceAperture(
        nodes, weights, [(frequency, mass)], _cylindrical(2, True, height),
        receiver=receiver,
    )
    points, cell = _cylinder_points(radius, height)
    shape = _cylindrical(2, True, height)(0, points)
    expected = _rayleigh(points, cell, shape, frequency, receiver)
    assert aperture.gain_modal()[0] == pytest.approx(
        expected / math.sqrt(mass), rel=2.0e-2, abs=1.0e-12
    )


def test_a_ring_mode_cancels_exactly_on_the_axis():
    radius, height = 0.08, 0.12
    nodes, weights = cylinder_surface(radius, height, 2000.0)
    rows = [(800.0, 0.06)]
    shape = _cylindrical(2, False, height)
    axial = SurfaceAperture(
        nodes, weights, rows, shape,
        receiver=(0.0, 0.0, 0.5 * height),
    )
    broadside = SurfaceAperture(
        nodes, weights, rows, shape,
        receiver=(1.0, 0.0, 0.5 * height),
    )
    alive = abs(broadside.gain_modal()[0])
    assert abs(axial.gain_modal()[0]) <= 1.0e-9 * alive
    assert alive > 1.0


def test_the_cap_breathing_mode_is_a_piston():
    radius, height, mass = 0.08, 0.04, 0.25
    cap = (radius ** 2 + height ** 2) / (2.0 * height)
    lip = 2.0 * math.atan(height / radius)
    area = 2.0 * PI * cap ** 2 * (1.0 - math.cos(lip))
    nodes, weights = spherical_cap_surface(radius, height, 20.0)
    aperture = SurfaceAperture(
        nodes, weights, [(20.0, mass)],
        lambda index, points: np.ones(len(points), dtype=float),
    )
    expected = 0.5 * RHO_AIR * 20.0 * area / math.sqrt(mass)
    # The 1/R and retarded-phase variation over the cap is a percent effect.
    assert aperture.gain_modal()[0] == pytest.approx(
        expected, rel=5.0e-2
    )


def test_a_cap_ring_mode_radiates_only_off_the_axis():
    radius, height, mass = 0.08, 0.04, 0.25
    mid = math.atan(height / radius)
    receiver = (math.sin(mid), 0.0, 0.5 * height - math.cos(mid))
    rows = [(100.0, mass), (3000.0, mass)]

    def shape(index, points):
        return _ring(points, 2)

    nodes, weights = spherical_cap_surface(radius, height, 3000.0)
    aperture = SurfaceAperture(nodes, weights, rows, shape, receiver=receiver)
    gains = np.abs(aperture.gain_modal())
    assert np.all(np.isfinite(gains))
    assert gains[1] > 10.0 * gains[0] > 0.0


def test_the_compiled_wall_and_bowl_carry_a_complex_gain():
    for scene in (vessel_scene(), bowl_scene()):
        bank = compile_assembly(scene).bank
        assert np.any(bank.radiation_gain.imag != 0.0)
        assert np.any(bank.radiation_gain.real != 0.0)
        gamma = np.log(1000.0) / bank.rt60_s
        damping = 2.0 * bank.mass_kg * gamma
        radiated = 4.0 * PI * np.abs(bank.radiation_gain) ** 2 / AIR_IMPEDANCE
        assert np.all(radiated <= damping * (1.0 + 1.0e-12))


