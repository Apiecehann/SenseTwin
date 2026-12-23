"""Parameterized presets compile into the expected topologies and numbers."""
from __future__ import annotations

import math

import numpy as np

from sensetwin.sensors.audio.pbr_engine.core.constants import (
    C_AIR, PI, RHO_AIR,
)
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.bodies import BodyGeometrySpec
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    compile_assembly,
    double_panel,
    guitar_body,
    sealed_box_lid,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.plate import (
    _plate_area_mean,
    _plate_f,
    _plate_modal_mass,
)


def test_sealed_lid_has_a_glued_cavity_and_one_contact_port():
    spec = sealed_box_lid()
    assert spec.name == "sealed_box_lid"
    assert [element.kind for element in spec.elements] == [
        "plate", "air_volume",
    ]
    assert [junction.kind for junction in spec.junctions] == ["glue"]
    assert spec.contact_ports == ("lid.center",)
    assert compile_assembly(spec).diagnostics.rank == 1


def test_double_panel_matches_its_two_dof_analytic_formula():
    bank = compile_assembly(double_panel()).bank
    mat = resolve_si_material("hardwood")
    a, b, thickness, gap = 0.50, 0.40, 0.003, 0.05
    geometry = BodyGeometrySpec(
        mat.name, "flat_plate", 1.0, (a, b, thickness),
        thickness, "free",
    )
    modal_mass = _plate_modal_mass(
        geometry, mat.density_kg_m3 * a * b * thickness, 1, 1
    )
    stiffness = (2.0 * PI * _plate_f(mat, geometry, 1, 1)) ** 2
    alpha = _plate_area_mean(geometry, 1, 1) / math.sqrt(modal_mass)
    air = RHO_AIR * C_AIR ** 2 * a * b / gap
    expected = np.asarray([
        math.sqrt(stiffness) / (2.0 * PI),
        math.sqrt(stiffness + 2.0 * air * alpha * alpha) / (2.0 * PI),
    ])
    np.testing.assert_allclose(bank.frequency_hz, expected, rtol=1.0e-10)


def test_double_panel_records_the_air_spring():
    spec = double_panel()
    assert [junction.kind for junction in spec.junctions] == ["spring"]
    assert spec.junctions[0].stiffness_n_m > 0.0
    assert compile_assembly(spec).diagnostics.n_modes == 2


def test_guitar_body_has_a_helmholtz_a0():
    spec = guitar_body()
    compiled = compile_assembly(spec)
    bank = compiled.bank
    area = 0.05 * 0.05
    length = 0.08
    effective = length + 1.7 * math.sqrt(area / PI)
    a0 = C_AIR / (2.0 * PI) * math.sqrt(area / (0.010 * effective))
    # Other bending modes can fall below the air resonance.
    index = np.argmin(abs(bank.frequency_hz - a0))
    assert abs(bank.frequency_hz[index] - a0) / a0 < 0.05
    assert bank.rt60_s[index] > 0.0
    assert compiled.diagnostics.grounded is True
    assert compiled.port_rows == {"top.bridge": 0}
    assert {junction.kind for junction in spec.junctions} == {
        "glue", "fluid",
    }
