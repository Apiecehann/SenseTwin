"""The closed-box scene: six panels, one cavity and its air inertia."""
from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import (
    AIR_IMPEDANCE, C_AIR, RHO_AIR,
)
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    AssemblySpecError,
    ElementSpec,
    JunctionSpec,
    PortSpec,
    box_scene,
    compile_assembly,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.elements import (
    build_component,
)
from sensetwin.sensors.audio.pbr_engine.render.rigid.pulse import (
    RigidPulseMixin,
)


def _panel(element_id: str) -> ElementSpec:
    return ElementSpec(
        element_id, "plate", "hardwood", (0.30, 0.20, 0.004),
        boundary="simply_supported", thickness_m=0.004,
        ports=(PortSpec("area", "area"),), max_modes=1,
    )


def _two_panel_spec(inertance: float) -> AssemblySpec:
    area = 0.30 * 0.20
    fluid = JunctionSpec(
        "cavity", "fluid", ("a.area", "b.area"), volume_m3=0.30 * 0.20 * 0.15,
        inertance_kg_m4=inertance,
    )
    return AssemblySpec((_panel("a"), _panel("b")), (fluid,))


def _event():
    return SimpleNamespace(
        time_s=0.005, energy_j=0.01, v_impact_m_s=1.0, tau_c_s=0.0003
    )


def test_box_scene_builds_six_panels_and_one_cavity():
    spec = box_scene()
    assert spec.name == "closed_box"
    assert [element.id for element in spec.elements] == [
        "top", "bottom", "left", "right", "front", "back",
    ]
    assert {element.kind for element in spec.elements} == {"plate"}
    assert len(spec.junctions) == 1
    cavity = spec.junctions[0]
    assert cavity.kind == "fluid"
    assert cavity.volume_m3 > 0.0
    assert cavity.inertance_kg_m4 > 0.0
    assert len(cavity.ports) == 6
    assert spec.contact_ports == ("top.p0",)


def test_box_scene_removing_the_cavity_changes_the_spectrum():
    spec = box_scene()
    sealed = compile_assembly(spec).bank
    open_air = compile_assembly(replace(spec, junctions=())).bank
    difference = np.max(np.abs(sealed.frequency_hz - open_air.frequency_hz))
    assert difference > 1.0


def test_box_scene_larger_cavity_lowers_the_first_mode():
    small = compile_assembly(box_scene()).bank
    large = compile_assembly(box_scene(dims_m=(0.30, 0.20, 0.30))).bank
    assert large.frequency_hz[0] < small.frequency_hz[0]


def test_box_scene_is_passive_and_radiates():
    bank = compile_assembly(box_scene()).bank
    gamma = np.log(1000.0) / bank.rt60_s
    damping = 2.0 * bank.mass_kg * gamma
    radiated = 4.0 * np.pi * bank.gain_rad ** 2 / AIR_IMPEDANCE
    assert float(np.sum(radiated)) <= float(np.sum(damping))
    assert np.all(radiated <= damping)
    assert np.all(bank.rt60_s > 0.0)


def test_box_scene_renders_finite_pressure():
    mat = resolve_si_material("hardwood")
    bank = compile_assembly(box_scene()).bank
    audio = RigidPulseMixin._render_modal_impacts(
        bank, [_event()], 4800, 0.05, mat, mat
    )
    assert np.all(np.isfinite(audio))
    assert float(np.max(np.abs(audio))) > 0.0


def test_fluid_inertance_lowers_the_relative_mode():
    without = _two_panel_spec(0.0)
    with_air = _two_panel_spec(0.02)
    f_without = compile_assembly(without).bank.frequency_hz[1]
    f_with = compile_assembly(with_air).bank.frequency_hz[1]
    assert f_with < f_without
    component = build_component(_panel("a"))
    stiffness = float(component.K[0, 0])
    area = 0.30 * 0.20
    coupling = area * float(component.port_maps["area"][0, 0])
    compliance = RHO_AIR * C_AIR ** 2 / 0.30 / 0.20 / 0.15
    expected = math.sqrt(
        (stiffness + 2.0 * compliance * coupling ** 2)
        / (1.0 + 2.0 * 0.02 * coupling ** 2)
    ) / (2.0 * math.pi)
    assert f_with == pytest.approx(expected, rel=1.0e-12)


def test_fluid_inertance_must_be_non_negative():
    fluid = JunctionSpec(
        "cavity", "fluid", ("a.area", "b.area"),
        volume_m3=0.009, inertance_kg_m4=-1.0,
    )
    with pytest.raises(AssemblySpecError):
        AssemblySpec((_panel("a"), _panel("b")), (fluid,))


def test_box_scene_rejects_walls_thicker_than_half_the_box():
    with pytest.raises(ValueError):
        box_scene(thickness_m=0.075)


def test_box_scene_has_one_contact_port_per_top_point():
    spec = box_scene(points=((0.0, 0.0, 0.0), (0.10, 0.05, 0.0)))
    assert spec.contact_ports == ("top.p0", "top.p1")
    compiled = compile_assembly(spec)
    assert compiled.bank.per_event_pickup_gains.shape[0] == 2
