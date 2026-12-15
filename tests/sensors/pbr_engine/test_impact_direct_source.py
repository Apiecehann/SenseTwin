"""Measured impact direct radiation comes from projected-body impedance."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import numpy as np
from scipy.signal import butter, sosfilt

from sensetwin.sensors.audio.pbr_engine.core.constants import (
    AIR_IMPEDANCE, C_AIR, RHO_AIR, SR,
)
from sensetwin.sensors.audio.pbr_engine.physics.bodies import BodyGeometrySpec
from sensetwin.sensors.audio.pbr_engine.physics.impact import (
    ImpactEvent, compile_two_body_impact_plan,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.plate import (
    _participating_mass,
)
from sensetwin.sensors.audio.pbr_engine.physics.impact.radiation_steps import (
    _projected_area,
    piston_radiation_resistance,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation import (
    CircularPlateAperture,
)
from sensetwin.sensors.audio.pbr_engine.render.rigid.mixin import (
    _resolved_front_source,
)
from sensetwin.sensors.audio.pbr_engine.si_materials import resolve_si_material


def _plan(measured=True):
    steel = resolve_si_material("steel")
    wood = resolve_si_material("hardwood")
    moving = BodyGeometrySpec(steel, "solid_sphere", 0.1, (0.02,) * 3)
    fixed = BodyGeometrySpec(
        wood, "solid_block", 1.0, (0.2, 0.2, 0.05), is_static=True)
    load = (0.03, 0.001, 30.0) if measured else None
    event = ImpactEvent(0.1, 0.3, measured_load=load, normal=(0.0, 0.0, 1.0))
    return compile_two_body_impact_plan(
        steel, wood, moving, fixed, (event,), resolved_geometry=True,
        pair_contact_radius_m=0.02)


def test_measured_direct_coefficient_uses_projected_face_and_mass():
    contact = _plan().contacts[0]
    steel = resolve_si_material("steel")
    wood = resolve_si_material("hardwood")
    moving = BodyGeometrySpec(steel, "solid_sphere", 0.1, (0.02,) * 3)
    fixed = BodyGeometrySpec(
        wood, "solid_block", 1.0, (0.2, 0.2, 0.05), is_static=True)
    area = math.pi * 0.02 ** 2
    mass = _participating_mass(steel, moving, fixed)
    pore = max(steel.porosity_fibrous, wood.porosity_fibrous)
    expected = RHO_AIR * area / (
        4.0 * math.pi * mass) * (1.0 - pore) ** 2
    assert contact.direct_pa_per_n_s == pytest.approx(expected)
    assert contact.direct_cutoff_hz == pytest.approx(
        C_AIR / (2.0 * math.pi * math.sqrt(area / math.pi)))


def test_projected_block_area_follows_contact_normal():
    steel = resolve_si_material("steel")
    block = BodyGeometrySpec(steel, "solid_block", 1.0, (0.1, 0.2, 0.3))
    assert _projected_area(block, (1.0, 0.0, 0.0)) == pytest.approx(0.06)
    assert _projected_area(block, (0.0, 1.0, 0.0)) == pytest.approx(0.03)
    assert _projected_area(block, (0.0, 0.0, 1.0)) == pytest.approx(0.02)


def test_measured_front_source_uses_force_not_force_derivative():
    contact = SimpleNamespace(
        direct_cutoff_hz=1.0e9, direct_pa_per_n_s=2.0)
    force = np.array([0.0, 1.0, 2.0, 1.0, 0.0])
    source = _resolved_front_source(
        contact, force, np.full(5, 1000.0), 5)
    lowpass = butter(1, 0.45 * SR, fs=SR, output="sos")
    np.testing.assert_array_equal(source, sosfilt(lowpass, 2.0 * force))


def test_authored_direct_source_keeps_compact_dipole_model():
    contact = _plan(measured=False).contacts[0]
    assert contact.direct_pa_per_n_s > 0.0
    assert contact.direct_cutoff_hz == 0.0


def test_piston_radiation_resistance_matches_low_frequency_pressure():
    area = 1.0e-6
    frequency = 1.0e-3
    resistance = piston_radiation_resistance(area, frequency)
    pressure_per_acceleration = math.sqrt(
        resistance * AIR_IMPEDANCE / (4.0 * math.pi)) / (
            2.0 * math.pi * frequency)
    assert pressure_per_acceleration == pytest.approx(
        RHO_AIR * area / (4.0 * math.pi), rel=1.0e-5)


def test_patch_pressure_matches_modal_resistance_times_velocity_squared():
    radius = 1.0e-3
    area = math.pi * radius * radius
    mass = 0.01
    frequency = 1000.0
    omega = 2.0 * math.pi * frequency
    aperture = CircularPlateAperture(
        radius, ((frequency, mass),), lambda _index, _ratio: 1.0)
    gain = aperture.gain_modal()[0] * math.sqrt(mass)
    resistance = 4.0 * math.pi * abs(gain) ** 2 / AIR_IMPEDANCE
    assert resistance == pytest.approx(
        piston_radiation_resistance(area, frequency), rel=1.0e-3)
    velocity = 0.01
    power = resistance * velocity * velocity
    pressure = gain * velocity
    assert power == pytest.approx(
        4.0 * math.pi * abs(pressure) ** 2 / AIR_IMPEDANCE, rel=1.0e-12)
    force = mass * omega * velocity
    source = RHO_AIR * area / (4.0 * math.pi * mass)
    ka = omega * radius / C_AIR
    predicted = source * force / math.sqrt(1.0 + ka * ka)
    assert predicted == pytest.approx(abs(pressure), rel=1.0e-3)


@pytest.mark.parametrize("area,frequency", [(0.0, 1.0), (1.0, 0.0)])
def test_piston_radiation_resistance_rejects_invalid_inputs(area, frequency):
    with pytest.raises(ValueError, match="positive"):
        piston_radiation_resistance(area, frequency)
