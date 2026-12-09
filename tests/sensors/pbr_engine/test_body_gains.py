"""Every face kind against an independent dense quadrature.

The aperture builders are the one radiation operator, so each one is checked
against a midpoint integral of its own surface with the same shape function
but an independent grid and area measure. The 4 pi free-field kernel is the
reference: rho0 f / (4 pi) * integral phi exp(-jk(r-1))/r dS.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR, PI, RHO_AIR
from sensetwin.sensors.audio.pbr_engine.physics import faces
from sensetwin.sensors.audio.pbr_engine.physics.modal.shapes import (
    cosine_shape,
    disk_shape,
    plate_shape,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.shell import (
    cap_lobe,
    shell_lobe,
)


def _kernel(points, receiver, frequency):
    offset = np.asarray(points, dtype=float) - np.asarray(receiver, dtype=float)
    distance = np.sqrt(np.sum(offset * offset, axis=1))
    k = 2.0 * PI * frequency / C_AIR
    return np.exp(-1j * k * (distance - 1.0)) / distance


def _integral(points, cell, shape, receiver, frequency, mass):
    kernel = _kernel(points, receiver, frequency)
    return (0.5 * RHO_AIR * frequency
            * np.sum(shape * kernel * cell) / math.sqrt(mass))


def _report(got, want):
    assert got == pytest.approx(want, rel=5.0e-3, abs=1.0e-14)


def test_a_wall_face_matches_a_dense_quadrature():
    radius, height, hz, mass = 0.036, 0.12, 1800.0, 0.05
    face = faces.wall(radius, height, (3, 0))
    got = faces.aperture(face, [((3, 0), hz, mass)]).gain_modal()[0]
    theta = (np.arange(720) + 0.5) / 720 * 2 * PI
    zz = (np.arange(120) + 0.5) / 120 * height
    tt, z2 = np.meshgrid(theta, zz, indexing="ij")
    points = np.column_stack((radius * np.cos(tt).ravel(),
                              radius * np.sin(tt).ravel(), z2.ravel()))
    shape = np.cos(3 * np.arctan2(points[:, 1], points[:, 0]))
    cell = 2 * PI * radius * height / (720 * 120)
    _report(got, _integral(points, cell, shape, face.receiver, hz, mass))


def test_a_cap_face_matches_a_dense_quadrature():
    radius, height, hz, mass = 0.06, 0.03, 2200.0, 0.03
    cap = (radius ** 2 + height ** 2) / (2 * height)
    lip = 2 * math.atan(height / radius)
    face = faces.cap(radius, height, (3, 0))
    got = faces.aperture(face, [((3, 0), hz, mass)]).gain_modal()[0]
    phi = (np.arange(160) + 0.5) / 160 * lip
    theta = (np.arange(720) + 0.5) / 720 * 2 * PI
    pp, tt = np.meshgrid(phi, theta, indexing="ij")
    points = np.column_stack((
        cap * np.cos(tt).ravel() * np.sin(pp).ravel(),
        cap * np.sin(tt).ravel() * np.sin(pp).ravel(),
        (cap * (1 - np.cos(pp))).ravel()))
    shape = np.sin(pp).ravel() ** 3 * np.cos(3 * tt.ravel())
    cell = (lip / 160) * (2 * PI / 720) * cap ** 2 * np.sin(pp).ravel()
    _report(got, _integral(points, cell, shape, face.receiver, hz, mass))


def test_a_sphere_face_matches_a_dense_quadrature():
    radius, hz, mass = 0.05, 2600.0, 0.6
    face = faces.sphere(radius, (2,))
    got = faces.aperture(face, [((2,), hz, mass)]).gain_modal()[0]
    u = (np.arange(200) + 0.5) / 200 * 2 - 1
    phi = (np.arange(400) + 0.5) / 400 * 2 * PI
    u2, p2 = np.meshgrid(u, phi, indexing="ij")
    sin_t = np.sqrt(1 - u2 ** 2)
    points = np.column_stack((
        radius * sin_t.ravel() * np.cos(p2).ravel(),
        radius * sin_t.ravel() * np.sin(p2).ravel(),
        (radius * u2).ravel()))
    shape = np.polynomial.legendre.legval(u2.ravel(), [0, 0, 1])
    cell = (2 / 200) * (2 * PI / 400) * radius ** 2
    _report(got, _integral(points, cell, shape, face.receiver, hz, mass))


def test_a_disk_face_matches_a_dense_quadrature():
    radius, hz, mass = 0.06, 900.0, 0.02
    face = faces.disk(radius, 1)
    got = faces.aperture(face, [((1,), hz, mass)]).gain_modal()[0]
    rr = (np.arange(200) + 0.5) / 200 * radius
    theta = (np.arange(360) + 0.5) / 360 * 2 * PI
    r2, t2 = np.meshgrid(rr, theta, indexing="ij")
    points = np.column_stack((r2.ravel() * np.cos(t2).ravel(),
                              r2.ravel() * np.sin(t2).ravel(),
                              np.zeros(r2.size)))
    shape = np.asarray([disk_shape(1, float(r) / radius, face.boundary)
                        for r in rr])
    cell = (radius / 200) * (2 * PI / 360) * r2.ravel()
    _report(got, _integral(points, cell, np.repeat(shape, 360),
                           face.receiver, hz, mass))


def _plate_points(dims, count):
    edge = (np.arange(count) + 0.5) / count
    uu, vv = np.meshgrid(edge, edge, indexing="ij")
    x = (uu - 0.5) * dims[0]
    y = (vv - 0.5) * dims[1]
    points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    return points, dims[0] * dims[1] / count ** 2


def test_a_panel_face_matches_a_dense_quadrature():
    dims, hz, mass = (0.30, 0.20, 0.02), 700.0, 0.5
    face = faces.panel(dims, (2, 1), receiver=faces.TABLE_RECEIVER)
    got = faces.aperture(face, [((2, 1), hz, mass)]).gain_modal()[0]
    points, cell = _plate_points(dims, 400)
    shape = plate_shape(dims, False, points, 2, 1)
    _report(got, _integral(points, cell, shape, face.receiver, hz, mass))


def test_a_tilt_face_matches_a_dense_quadrature():
    dims, hz, mass = (0.10, 0.08, 0.03), 500.0, 0.2
    receiver = (0.25, 0.0, math.sqrt(0.9375))
    face = faces.tilt(dims, 0, receiver=receiver)
    got = faces.aperture(face, [((), hz, mass)]).gain_modal()[0]
    points, cell = _plate_points(dims, 400)
    shape = 2 * (0.5 + points[:, 0] / dims[0]) - 1
    _report(got, _integral(points, cell, shape, receiver, hz, mass))


def test_a_block_cosine_face_matches_a_dense_quadrature():
    dims, hz, mass = (0.10, 0.04, 0.03), 1400.0, 0.4
    face = faces.block(dims, "bend", (1,))
    got = faces.aperture(face, [((1,), hz, mass)]).gain_modal()[0]
    points, cell = _plate_points(dims, 400)
    shape = np.cos(1.5 * PI * points[:, 0] / dims[0])
    _report(got, _integral(points, cell, shape, face.receiver, hz, mass))


def test_a_rod_face_matches_a_dense_quadrature():
    length, diameter, hz, mass = 0.30, 0.004, 600.0, 0.01
    face = faces.cosine_rod(length, diameter, (1,))
    got = faces.aperture(face, [((1,), hz, mass)]).gain_modal()[0]
    points, cell = _plate_points((length, diameter), 300)
    shape = cosine_shape(1, 0.5 + points[:, 0] / length, 1.0)
    _report(got, _integral(points, cell, shape, face.receiver, hz, mass))


def test_a_piston_face_is_the_free_field_limit():
    dims, area = (0.02, 0.02), 4.0e-4
    gain = faces.aperture(faces.piston(dims), [((), 1.0, 1.0)]).gain_modal()[0]
    assert abs(gain.imag) < 1.0e-6 * abs(gain)
    assert gain.real == pytest.approx(0.5 * RHO_AIR * area, rel=1.0e-3)


def test_a_piston_pair_carries_both_end_faces():
    dims, area = (0.04, 0.03), 1.2e-3
    gain = faces.aperture(
        faces.piston_pair(dims, 0.05), [((), 1.0, 1.0)]).gain_modal()[0]
    assert gain.real == pytest.approx(RHO_AIR * area, rel=2.0e-2)
    assert gain.real > 0.0


def test_a_disk_pair_carries_both_end_faces():
    radius, hz, mass = 0.004, 8300.0, 0.02
    face = faces.disk_pair(radius, 0.30)
    gain = faces.aperture(face, [((), hz, mass)]).gain_modal()[0] * math.sqrt(mass)
    single = 0.5 * RHO_AIR * hz * PI * radius ** 2
    assert abs(gain) > 0.5 * single


def test_a_torsion_warp_is_computed_and_small():
    face = faces.torsion((0.05, 0.04, 0.03), 0)
    gain = faces.aperture(face, [((), 3000.0, 0.1)]).gain_modal()[0]
    piston = faces.aperture(
        faces.piston((0.04, 0.03)), [((), 3000.0, 0.1)]).gain_modal()[0]
    assert 0.0 < abs(gain) < 0.2 * abs(piston)

