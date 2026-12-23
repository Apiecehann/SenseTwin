"""Rod scenes: wire rack and cylinder mode parity."""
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
    PortSpec,
    compile_assembly,
    solid_cylinder_scene,
    wire_rack_scene,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.elements import (
    build_component,
)
from sensetwin.sensors.audio.pbr_engine.render.rigid.pulse import (
    RigidPulseMixin,
)

_WIRE = (0.25, 0.002)
_CYLINDER = (0.02, 0.15)


def _event():
    return SimpleNamespace(
        time_s=0.005, energy_j=0.01, v_impact_m_s=1.0, tau_c_s=0.0003
    )


def _legacy_wire(material="steel"):
    mat = resolve_si_material(material)
    length, diameter = _WIRE
    mass = mat.density_kg_m3 * math.pi * (diameter / 2.0) ** 2 * length
    geom = BodyGeometrySpec(
        mat.name, "wire_rack", mass,
        (length, diameter, diameter), 0.0, "wire_rack",
    )
    return mat, compile_body_resonator(
        mat, geom, strike_points=[(0.0, 0.0, 0.0)]
    )


def _legacy_cylinder(material="hardwood"):
    mat = resolve_si_material(material)
    radius, length = _CYLINDER
    mass = mat.density_kg_m3 * math.pi * radius ** 2 * length
    geom = BodyGeometrySpec(
        mat.name, "solid_cylinder", mass,
        (radius, length, radius), 0.0, "table_resting",
    )
    return mat, compile_body_resonator(
        mat, geom, strike_points=[(0.0, 0.0, 0.0)]
    )


def test_wire_rack_scene_builds_one_rod():
    spec = wire_rack_scene()
    assert spec.name == "wire_rack"
    element = spec.elements[0]
    assert element.kind == "rod"
    assert element.boundary == "clamped"
    assert element.dims_m == (_WIRE[0], _WIRE[1], _WIRE[1])
    assert spec.contact_ports == ("wire.p0",)


def test_cylinder_scene_builds_one_rod():
    spec = solid_cylinder_scene()
    element = spec.elements[0]
    assert element.kind == "rod"
    assert element.boundary == "free"
    assert element.dims_m == (
        _CYLINDER[1], 2.0 * _CYLINDER[0], 2.0 * _CYLINDER[0],
    )
    assert spec.contact_ports == ("cylinder.p0",)


@pytest.mark.parametrize("kind", ["wire", "cylinder"])
def test_rod_scene_matches_the_legacy_rod_frequencies(kind):
    if kind == "wire":
        scene = wire_rack_scene()
        _, legacy = _legacy_wire()
    else:
        scene = solid_cylinder_scene()
        _, legacy = _legacy_cylinder()
    bank = compile_assembly(scene).bank
    assert bank.frequency_hz.size == legacy.frequency_hz.size > 0
    np.testing.assert_allclose(
        np.sort(bank.frequency_hz),
        np.sort(legacy.frequency_hz),
        rtol=1.0e-12,
    )


def test_rod_labels_keep_bending_and_axial_families():
    bank = compile_assembly(wire_rack_scene()).bank
    labels = [label.split(":", 1)[1] for label in bank.labels]
    assert labels.count("rod_bend") == len(labels) - 1
    assert labels.count("rod_axial") == 1


def test_rod_scene_mass_matches_the_cylinder_geometry():
    mat = resolve_si_material("hardwood")
    component = build_component(solid_cylinder_scene().elements[0])
    radius, length = _CYLINDER
    expected = mat.density_kg_m3 * math.pi * radius ** 2 * length
    assert component.total_mass_kg == pytest.approx(expected)


def test_rod_scene_honours_the_mode_cap():
    bank = compile_assembly(wire_rack_scene(max_modes=2)).bank
    assert bank.frequency_hz.size == 2


def test_rod_scene_is_passive_and_radiates():
    for scene in (wire_rack_scene(), solid_cylinder_scene()):
        bank = compile_assembly(scene).bank
        gamma = np.log(1000.0) / bank.rt60_s
        damping = 2.0 * bank.mass_kg * gamma
        radiated = 4.0 * np.pi * bank.radiation_magnitude ** 2 / AIR_IMPEDANCE
        assert float(np.sum(radiated)) <= float(np.sum(damping))
        assert np.all(radiated <= damping)
        assert np.all(bank.rt60_s > 0.0)


def test_rod_scene_renders_finite_pressure():
    mat = resolve_si_material("steel")
    for scene in (wire_rack_scene(), solid_cylinder_scene()):
        bank = compile_assembly(scene).bank
        audio = RigidPulseMixin._render_modal_impacts(
            bank, [_event()], 4800, 0.05, mat, mat
        )
        assert np.all(np.isfinite(audio))
        assert float(np.max(np.abs(audio))) > 0.0


def test_a_rod_rejects_a_ring_port():
    element = ElementSpec(
        "wire", "rod", "steel", (0.25, 0.002, 0.002),
        ports=(PortSpec("ring", "ring", radius_m=0.001),),
    )
    with pytest.raises(AssemblySpecError):
        AssemblySpec((element,), ())


@pytest.mark.parametrize("name", ["length_m", "diameter_m"])
def test_wire_rack_scene_rejects_non_positive_dimensions(name):
    with pytest.raises(ValueError):
        wire_rack_scene(**{name: 0.0})
