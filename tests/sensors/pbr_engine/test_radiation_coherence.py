"""Coherent complex radiation: Rayleigh aperture and bank readout."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import AIR_IMPEDANCE
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.bank import ModalBank
from sensetwin.sensors.audio.pbr_engine.physics.bodies import BodyGeometrySpec
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    box_scene,
    compile_assembly,
    wall_scene,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.aperture import (
    CircularPlateAperture,
    PlateAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.plate import (
    _plate_modal_mass,
    _plate_phi,
)
from sensetwin.sensors.audio.pbr_engine.render.rigid.pulse import (
    RigidPulseMixin,
)


def _plate_aperture(normal_sign=1.0):
    mat = resolve_si_material("steel")
    dims = (0.40, 0.20, 0.002)
    mass = mat.density_kg_m3 * dims[0] * dims[1] * dims[2]
    geom = BodyGeometrySpec(
        mat.name, "flat_plate", mass, dims, dims[2], "free"
    )
    rows = [(1, 1, 100.0, _plate_modal_mass(geom, mass, 1, 1))]
    return PlateAperture(
        dims, rows,
        lambda points, m, n: _plate_phi(geom, points, m, n),
        normal_sign=normal_sign,
    )


def _event():
    return SimpleNamespace(
        time_s=0.005, energy_j=0.01, v_impact_m_s=1.0, tau_c_s=0.0003
    )


def test_opposite_surface_signs_cancel_coherently():
    positive = _plate_aperture(1.0).gain_at(100.0)
    negative = _plate_aperture(-1.0).gain_at(100.0)
    assert abs(positive[0]) > 0.0
    np.testing.assert_allclose(positive + negative, 0.0, atol=1.0e-12)
    np.testing.assert_allclose(
        positive - negative, 2.0 * positive, atol=1.0e-12
    )


def test_an_even_plate_mode_carries_no_low_frequency_monopole():
    aperture = _plate_aperture()
    even = PlateAperture(
        aperture.dims_m, ((2, 1, 300.0, 1.0),), aperture.shape
    )
    even_gain = even.gain_at(300.0)
    odd_gain = aperture.gain_at(100.0)
    assert abs(even_gain[0]) < 1.0e-3 * abs(odd_gain[0])


def test_box_bank_carries_a_complex_gain():
    bank = compile_assembly(box_scene()).bank
    assert np.iscomplexobj(bank.radiation_gain)
    assert np.any(np.abs(bank.radiation_gain.imag) > 1.0e-12)
    gamma = np.log(1000.0) / bank.rt60_s
    damping = 2.0 * bank.mass_kg * gamma
    radiated = (4.0 * np.pi * bank.radiation_magnitude ** 2
                / AIR_IMPEDANCE)
    assert np.all(radiated <= damping * (1.0 + 1.0e-12))


def test_circular_plate_aperture_is_complex_and_finite():
    aperture = CircularPlateAperture(
        0.08,
        ((150.0, 0.02), (420.0, 0.02)),
        lambda index, ratio: (
            (1.0 - ratio * ratio) if index == 0
            else (1.0 - 5.0 * ratio ** 2 + 4.0 * ratio ** 4)
        ),
    )
    gain = aperture.gain_at(150.0)
    assert gain.shape == (2,)
    assert np.iscomplexobj(gain)
    assert abs(gain[0]) > 0.0
    assert np.all(np.isfinite(gain))


def test_wall_bank_uses_its_complex_aperture():
    bank = compile_assembly(wall_scene()).bank
    assert np.iscomplexobj(bank.radiation_gain)
    assert np.any(np.abs(bank.radiation_gain.imag) > 1.0e-12)


def test_modal_bank_exposes_signed_complex_components():
    bank = ModalBank(
        np.array([500.0]), np.array([0.2]), np.array([1.0]),
        np.array([-1.0 + 2.0j]), np.array([[1.0]]), ("plate",),
        np.array([0.01]),
    )
    np.testing.assert_array_equal(bank.gain_rad, [-1.0])
    np.testing.assert_array_equal(bank.quadrature_gain, [2.0])
    np.testing.assert_allclose(bank.radiation_magnitude, [np.sqrt(5.0)])
    np.testing.assert_array_equal(bank.radiation_gain, [-1.0 + 2.0j])


def test_a_negative_gain_flips_the_rendered_pressure():
    mat = resolve_si_material("steel")
    positive = ModalBank(
        np.array([500.0]), np.array([0.2]), np.array([1.0]),
        np.array([1.0 + 0.0j]), np.array([[1.0]]), ("plate",),
        np.array([0.01]),
    )
    negative = replace(positive, radiation_gain=np.array([-1.0 + 0.0j]))
    first = RigidPulseMixin._render_modal_impacts(
        positive, [_event()], 4800, 0.05, mat, mat, include_direct=False
    )
    second = RigidPulseMixin._render_modal_impacts(
        negative, [_event()], 4800, 0.05, mat, mat, include_direct=False
    )
    np.testing.assert_allclose(second, -first, atol=1.0e-12)


def test_the_renderer_uses_the_imaginary_radiation_component():
    mat = resolve_si_material("steel")
    bank = ModalBank(
        np.array([500.0]), np.array([0.2]), np.array([1.0]),
        np.array([1.0 + 2.0j]), np.array([[1.0]]), ("plate",),
        np.array([0.01]),
    )
    real_only = replace(bank, radiation_gain=np.array([1.0 + 0.0j]))
    first = RigidPulseMixin._render_modal_impacts(
        bank, [_event()], 4800, 0.05, mat, mat
    )
    second = RigidPulseMixin._render_modal_impacts(
        real_only, [_event()], 4800, 0.05, mat, mat
    )
    assert np.all(np.isfinite(first))
    assert float(np.max(np.abs(first - second))) > 0.0
