"""Stair tread scene: thick-plate bending and surface-wave parity."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import AIR_IMPEDANCE
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.bodies import BodyGeometrySpec
from sensetwin.sensors.audio.pbr_engine.physics.body import (
    compile_body_resonator,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    AssemblySpecError,
    ElementSpec,
    compile_assembly,
    stair_tread_scene,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.elements import (
    build_component,
)
from sensetwin.sensors.audio.pbr_engine.render.rigid.pulse import (
    RigidPulseMixin,
)

_TREAD = (0.30, 0.25, 0.04)


def _event():
    return SimpleNamespace(
        time_s=0.005, energy_j=0.01, v_impact_m_s=1.0, tau_c_s=0.0003
    )


def _legacy_tread(material="hardwood"):
    mat = resolve_si_material(material)
    length, width, thickness = _TREAD
    mass = mat.density_kg_m3 * length * width * thickness
    geom = BodyGeometrySpec(
        mat.name, "stair_tread", mass, _TREAD, thickness, "fixed_static"
    )
    return mat, compile_body_resonator(
        mat, geom, strike_points=[(0.0, 0.0, 0.0)]
    )


def test_tread_scene_builds_one_thick_plate():
    spec = stair_tread_scene()
    assert spec.name == "stair_tread"
    element = spec.elements[0]
    assert element.kind == "thick_plate"
    assert element.thickness_m == _TREAD[2]
    assert element.boundary == "clamped"
    assert spec.contact_ports == ("tread.p0",)


def test_tread_scene_matches_the_legacy_tread_frequencies():
    _, legacy = _legacy_tread()
    bank = compile_assembly(stair_tread_scene()).bank
    assert bank.frequency_hz.size == legacy.frequency_hz.size > 0
    np.testing.assert_allclose(
        np.sort(bank.frequency_hz),
        np.sort(legacy.frequency_hz),
        rtol=1.0e-12,
    )


def test_tread_labels_keep_bending_and_surface_families():
    bank = compile_assembly(stair_tread_scene()).bank
    labels = [label.split(":", 1)[1] for label in bank.labels]
    assert labels.count("tread_bend") == len(labels) // 2
    assert labels.count("surface_wave") == len(labels) // 2


def test_tread_scene_mass_matches_the_plate_geometry():
    mat = resolve_si_material("hardwood")
    component = build_component(stair_tread_scene().elements[0])
    expected = (mat.density_kg_m3
                * _TREAD[0] * _TREAD[1] * _TREAD[2])
    assert component.total_mass_kg == pytest.approx(expected)


def test_tread_scene_honours_the_mode_cap():
    bank = compile_assembly(stair_tread_scene(max_modes=3)).bank
    assert bank.frequency_hz.size == 3


def test_tread_scene_is_passive_and_radiates():
    bank = compile_assembly(stair_tread_scene()).bank
    gamma = np.log(1000.0) / bank.rt60_s
    damping = 2.0 * bank.mass_kg * gamma
    radiated = 4.0 * np.pi * bank.radiation_magnitude ** 2 / AIR_IMPEDANCE
    assert float(np.sum(radiated)) <= float(np.sum(damping))
    assert np.all(radiated <= damping)
    assert np.all(bank.rt60_s > 0.0)


def test_tread_scene_renders_finite_pressure():
    mat = resolve_si_material("hardwood")
    bank = compile_assembly(stair_tread_scene()).bank
    audio = RigidPulseMixin._render_modal_impacts(
        bank, [_event()], 4800, 0.05, mat, mat
    )
    assert np.all(np.isfinite(audio))
    assert float(np.max(np.abs(audio))) > 0.0


def test_a_thick_plate_needs_a_thickness():
    element = ElementSpec(
        "tread", "thick_plate", "hardwood", _TREAD,
        boundary="clamped",
    )
    with pytest.raises(AssemblySpecError):
        AssemblySpec((element,), ())


def test_tread_scene_rejects_an_unsupported_boundary():
    with pytest.raises(AssemblySpecError):
        stair_tread_scene(boundary="table_resting")


@pytest.mark.parametrize(
    "name", ["length_m", "width_m", "thickness_m"]
)
def test_tread_scene_rejects_non_positive_dimensions(name):
    with pytest.raises(ValueError):
        stair_tread_scene(**{name: 0.0})
