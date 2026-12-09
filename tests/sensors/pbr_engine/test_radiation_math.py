"""Analytic checks for the coherent panel radiation representation.

The aperture is the engine's one radiation rule, so these tests pin it
against an independent Rayleigh quadrature instead of against a stored
baseline: the low-frequency limit is the net volume velocity, the retarded
phase is resolved by the adaptive order, and a panel bank carries exactly
that integral per unit modal velocity.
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
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.bodies import BodyGeometrySpec
from sensetwin.sensors.audio.pbr_engine.physics.body import (
    compile_body_resonator,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.plate import (
    _plate_phi,
    _table_modes,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation import PlateAperture

DENSE_COUNT = 1200


def _panel(shape="flat_table", dims=(0.80, 0.50, 0.030), mass=12.0):
    material = resolve_si_material("hardwood")
    return BodyGeometrySpec(
        material.name, shape, mass, dims, dims[2], "table_resting"
    )


def _rayleigh(geom, m, n, frequency_hz, count=DENSE_COUNT):
    """One-metre pressure per unit modal velocity, independent of the aperture.

    This is ``rho0 f integral phi exp(-jk(r-1))/r dS`` on a midpoint grid.
    """
    edge = (np.arange(count) + 0.5) / count
    uu, vv = np.meshgrid(edge, edge, indexing="ij")
    x = (uu - 0.5) * geom.dims_m[0]
    y = (vv - 0.5) * geom.dims_m[1]
    points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    shape = _plate_phi(geom, points, m, n).reshape(uu.shape)
    distance = np.sqrt(1.0 + x ** 2 + y ** 2)
    k = 2.0 * PI * frequency_hz / C_AIR
    kernel = np.exp(-1j * k * (distance - 1.0)) / distance
    cell = geom.dims_m[0] * geom.dims_m[1] / count ** 2
    return 0.5 * RHO_AIR * frequency_hz * np.sum(shape * kernel) * cell


def test_the_aperture_is_the_rayleigh_integral():
    geom = _panel()
    mass = 0.9
    rows = [(m, n, frequency_hz, mass)
            for m, n in ((1, 1), (1, 2), (3, 2))
            for frequency_hz in (60.0, 500.0, 1200.0)]
    aperture = PlateAperture(
        geom.dims_m, rows,
        lambda points, m, n: _plate_phi(geom, points, m, n),
    )
    for index, (m, n, frequency_hz, _) in enumerate(rows):
        expected = _rayleigh(geom, m, n, frequency_hz) / math.sqrt(mass)
        assert aperture.gain_at(frequency_hz)[index] == pytest.approx(
            expected, rel=5.0e-3, abs=1.0e-12)


def test_low_frequency_gain_is_the_net_volume_velocity():
    # A small panel makes the one-metre distance uniform, so the compact
    # limit is exactly the net volume velocity integral 4A/pi^2.
    geom = _panel(dims=(0.02, 0.02, 0.001), mass=1.7)
    mass = 1.7
    aperture = PlateAperture(
        geom.dims_m, [(1, 1, 1.0, mass)],
        lambda points, m, n: _plate_phi(geom, points, m, n),
    )
    area = geom.dims_m[0] * geom.dims_m[1]
    expected = 0.5 * RHO_AIR * 1.0 * 4.0 * area / PI ** 2 / math.sqrt(mass)
    gain = aperture.gain_at(1.0)[0]
    assert abs(gain.imag) < 1.0e-6 * abs(gain)
    assert gain.real == pytest.approx(expected, rel=1.0e-3)


def test_antisymmetric_modes_do_not_radiate():
    geom = _panel()
    rows = [(m, n, frequency_hz, 1.0)
            for m, n in ((2, 1), (1, 2), (2, 3))
            for frequency_hz in (40.0, 3000.0)]
    aperture = PlateAperture(
        geom.dims_m, rows,
        lambda points, m, n: _plate_phi(geom, points, m, n),
    )
    for frequency_hz in (40.0, 3000.0):
        assert np.all(np.abs(aperture.gain_at(frequency_hz)) < 1.0e-12)


def test_the_quadrature_order_resolves_the_retarded_phase():
    geom = _panel(dims=(1.0, 0.65, 0.035))
    rows = [(1, 1, 900.0, 3.0)]
    shape = lambda points, m, n: _plate_phi(geom, points, m, n)
    coarse = PlateAperture(geom.dims_m, rows, shape)
    fine = PlateAperture(geom.dims_m, [(1, 1, 3600.0, 3.0)], shape)
    reference = fine.gain_at(900.0)[0]
    assert coarse.gain_at(900.0)[0] == pytest.approx(reference, rel=1.0e-4)


def test_a_square_panel_is_symmetric_under_an_index_swap():
    geom = _panel(dims=(0.5, 0.5, 0.02), mass=3.0)
    rows = [(2, 1, 800.0, 1.0), (1, 2, 800.0, 1.0)]
    aperture = PlateAperture(
        geom.dims_m, rows,
        lambda points, m, n: _plate_phi(geom, points, m, n),
    )
    gain = aperture.gain_at(800.0)
    assert gain[0] == pytest.approx(gain[1], rel=1.0e-12)


def test_a_panel_bank_carries_the_rayleigh_integral():
    material = resolve_si_material("hardwood")
    geom = _panel()
    bank = compile_body_resonator(material, geom)
    assert set(bank.labels) == {"plate"}
    orders = [(m, n) for m, n, _ in _table_modes(material, geom)]
    plate = np.asarray(bank.labels) == "plate"
    indices = np.flatnonzero(plate)[
        np.argsort(-np.abs(bank.radiation_gain[plate]))[:3]
    ]
    for index in indices:
        m, n = orders[index]
        expected = _rayleigh(
            geom, m, n, float(bank.frequency_hz[index])
        )
        assert bank.radiation_gain[index] == pytest.approx(
            expected, rel=1.0e-3, abs=1.0e-9)


def test_a_panel_bank_stays_passive():
    geom = _panel()
    bank = compile_body_resonator(resolve_si_material("hardwood"), geom)
    gain = np.asarray(bank.radiation_gain)
    radiated = 4.0 * PI * np.abs(gain) ** 2 / AIR_IMPEDANCE
    eta_rad = radiated / (2.0 * PI * bank.frequency_hz * bank.mass_kg)
    assert np.all(eta_rad >= 0.0)
    assert np.all(eta_rad < bank.loss_eta)
    assert np.allclose(
        bank.rt60_s,
        np.log(1000.0) / (PI * bank.frequency_hz * bank.loss_eta),
    )

