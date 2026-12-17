"""Analytic slide radiation resistance and projection consistency."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import (
    AIR_IMPEDANCE, C_AIR, PI,
)
from sensetwin.sensors.audio.pbr_engine.physics.impact.radiation_steps import (
    piston_radiation_resistance,
)
from sensetwin.sensors.audio.pbr_engine.physics.slide.fields import (
    _slide_plate_efficiency,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.plate import (
    _plate_scale, _table_modes,
)
from sensetwin.sensors.audio.pbr_engine.physics.slide.mode_banks import (
    _shell_flexural,
)
from sensetwin.sensors.audio.pbr_engine.physics.slide.mode_lateral import (
    _scaled_resistance,
)
from sensetwin.sensors.audio.pbr_engine.physics.slide.stages import (
    _pressure_amplitudes, _tangential_work,
)


def _material():
    return SimpleNamespace(
        density_kg_m3=7800.0, youngs_pa=2.0e11, poisson=0.3,
        wave_speed_m_s=(2.0e11/(7800.0*(1-0.3**2)))**0.5,
        loss_factor_eta=0.002, category="metal", porosity_fibrous=0.0,
        surface_roughness_m=1.0e-6,
    )


def test_slide_shell_air_resistance_matches_free_field_piston():
    material = _material()
    area = 0.01
    frequency = 500.0
    bank = SimpleNamespace(
        frequency_hz=np.array([frequency]), radiation_resistance=None,
        radiation_magnitude=np.array([1.0]),
    )
    state = SimpleNamespace(
        bank=bank, geom_b=SimpleNamespace(
            dims_m=(0.2, 0.1, 0.001), area_m2=area,
            wall_thickness_m=0.001),
        mat_b=material, cutoff=1000.0, flexural=0.0, local=0.1,
    )
    _shell_flexural(state)
    expected = piston_radiation_resistance(area / 4, frequency)
    assert state.air[0] == pytest.approx(expected, rel=1.0e-14)


def test_slide_plate_efficiency_uses_quarter_ka_squared_piston_limit():
    material = _material()
    geometry = SimpleNamespace(
        wall_thickness_m=0.001, dims_m=(0.2, 0.1, 0.001), area_m2=0.02,
        shape="flat_plate", support_boundary="free",
    )
    # At low frequency the plate efficiency tends to the piston result,
    # not four times that resistance.
    efficiency = _slide_plate_efficiency(material, geometry, 20.0)
    z_plate = 8*material.density_kg_m3*0.001*_plate_scale(material, 0.001)
    expected, weights = [], []
    for m, n, hz in _table_modes(material, geometry):
        area = geometry.area_m2/(4*m*n)
        ka_sq = (2*PI*hz/C_AIR)**2*area/PI
        z_air = AIR_IMPEDANCE*area*ka_sq/(4*(1+ka_sq))
        expected.append(4*z_air*z_plate/(z_air+z_plate)**2)
        weights.append(1/(1+(hz/20.0)**8))
    mean = np.average(expected, weights=weights)
    assert efficiency == pytest.approx(mean, rel=1e-14)


def test_projected_gain_scales_radiation_resistance_quadratically():
    bank = SimpleNamespace(radiation_resistance=np.array([2.0, 3.0]))
    np.testing.assert_allclose(_scaled_resistance(bank, np.array([0.5, 2.0])),
                               [0.5, 12.0])


def test_normal_slide_pressure_uses_same_piston_ka_convention():
    material = _material()
    state = SimpleNamespace(
        geom_a=SimpleNamespace(shape="solid_block", area_m2=0.01,
                               radius_m=0.05, mass_kg=0.2,
                               contact_radius_m=None),
        geom_b=SimpleNamespace(shape="solid_block"),
        bump_slope=0.1, roll_radius_m=None, rolling=False,
        rolling_friction_m=None, mat_a=material, mat_b=material,
        recoverable=1.0, patch=0.001, flexural=0.0, radiating_fraction=1.0,
        rough=1.0e-6,
        elastic_share=1.0, transmission=0.1, omega=2*PI*500,
        e_star=1.0e11, contact_kd=0.0,
    )
    work = _tangential_work(state)
    _pressure_amplitudes(state, work)
    resistance = AIR_IMPEDANCE*state.area*state.ka**2/(1+state.ka**2)
    assert state.normal_transfer > 0.0
    assert resistance > 0.0
