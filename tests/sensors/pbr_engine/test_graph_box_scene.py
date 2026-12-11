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
from sensetwin.sensors.audio.pbr_engine.physics.bodies import BodyGeometrySpec
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    AssemblySpecError,
    ElementSpec,
    JunctionSpec,
    ModalInertia,
    PortSpec,
    box_scene,
    compile_assembly,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.elements import (
    build_component,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.plate import (
    _plate_area_mean,
    _plate_f,
    _plate_modal_mass,
)
from sensetwin.sensors.audio.pbr_engine.physics.sided_kernel import CAVITY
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
    assert difference > 10.0


def test_box_scene_edge_loss_shortens_the_decay():
    spec = box_scene()
    plain = replace(
        spec,
        elements=tuple(
            replace(element, profile=None) for element in spec.elements
        ),
    )
    damped = compile_assembly(spec).bank
    bare = compile_assembly(plain).bank
    assert float(np.max(damped.rt60_s)) < float(np.max(bare.rt60_s))


def test_box_scene_keeps_physical_area_ports_and_radiation():
    element = box_scene().elements[0]
    bare = replace(element, profile=None)
    calibrated = build_component(element)
    physical = build_component(bare)
    np.testing.assert_allclose(
        calibrated.port_maps["area"], physical.port_maps["area"],
        rtol=1.0e-12,
    )
    np.testing.assert_allclose(
        calibrated.radiation_resistance, physical.radiation_resistance,
        rtol=1.0e-12,
    )


def test_box_scene_port_mobility_is_reciprocal():
    spec = box_scene(points=((0.0, 0.0, 0.0), (0.10, 0.05, 0.0)))
    bank = compile_assembly(spec).bank
    omega = 2.0 * np.pi * 300.0
    omega_k = 2.0 * np.pi * bank.frequency_hz
    denominator = (omega_k ** 2 - omega ** 2
                   + 1j * bank.loss_eta * omega_k * omega)
    mobility = (bank.per_event_pickup_gains
                * (1.0 / denominator)) @ bank.per_event_pickup_gains.T
    scale = max(abs(mobility[0, 1]), abs(mobility[1, 0]))
    assert abs(mobility[0, 1] - mobility[1, 0]) <= 1.0e-9 * max(
        scale, 1.0
    )


def test_box_scene_larger_cavity_lowers_the_first_mode():
    small = compile_assembly(box_scene()).bank
    large = compile_assembly(box_scene(dims_m=(0.30, 0.20, 0.30))).bank
    assert large.frequency_hz[0] < small.frequency_hz[0]


def test_box_scene_is_passive_and_radiates():
    bank = compile_assembly(box_scene()).bank
    gamma = np.log(1000.0) / bank.rt60_s
    damping = 2.0 * bank.mass_kg * gamma
    radiated = 4.0 * np.pi * bank.radiation_magnitude ** 2 / AIR_IMPEDANCE
    assert np.all(radiated <= damping * (1.0 + 1.0e-12))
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


def test_every_box_panel_states_the_cavity_behind_it():
    for element in box_scene().elements:
        assert element.environment == CAVITY, element.id
        component = build_component(element)
        assert all(face.back is not None for face in component.faces), (
            element.id)


def test_a_stated_panel_mass_sets_every_panel():
    stock = 0.052
    compiled = compile_assembly(box_scene(panel_mass_kg=stock, max_modes=12))
    labels = compiled.bank.labels
    modal = compiled.mode_inertia
    assert modal is not None
    assert all(isinstance(record, ModalInertia) for record in modal)
    assert all(record.coordinate == "length" and record.unit == "kg"
               for record in modal)
    for panel in ("top", "bottom", "left", "right", "front", "back"):
        index = labels.index(f"{panel}:plate_11")
        assert modal[index].value == pytest.approx(stock, rel=1.0e-12), panel


def test_the_cavity_splits_the_opposed_panel_pair():
    """The two opposed panels' fundamental is a pair.

    Without the cavity both sit on the dry panel frequency; with it the
    volume-changing partner carries the trapped air's compliance and rises,
    while the volume-preserving one keeps the dry frequency.
    """
    spec = box_scene()
    opened = compile_assembly(replace(spec, junctions=())).bank
    sealed = compile_assembly(spec).bank
    names = ("top:plate_11", "bottom:plate_11")
    free = [opened.frequency_hz[opened.labels.index(name)]
            for name in names]
    loaded = sorted(sealed.frequency_hz[sealed.labels.index(name)]
                    for name in names)
    assert free[0] == pytest.approx(free[1], rel=1.0e-12)
    assert loaded[0] == pytest.approx(free[0], rel=1.0e-9)
    assert loaded[1] > loaded[0]


def _cube_geometry(side: float, thickness: float):
    mat = resolve_si_material("hardwood")
    body = mat.density_kg_m3 * side * side * thickness
    geom = BodyGeometrySpec(
        mat.name, "orthotropic_plate", body,
        (side, side, thickness), thickness, "free",
    )
    return mat, body, geom


def test_box_scene_panel_mode_matches_the_plate_formula():
    side, thickness = 0.20, 0.004
    _, _, geom = _cube_geometry(side, thickness)
    mat = resolve_si_material("hardwood")
    expected = _plate_f(mat, geom, 1, 1)
    bank = compile_assembly(box_scene(
        dims_m=(side, side, side), thickness_m=thickness
    )).bank
    nearest = float(np.min(np.abs(bank.frequency_hz - expected)))
    assert nearest < 1.0e-9 * expected


def test_box_scene_cavity_mode_matches_a_six_panel_reference():
    side, thickness = 0.20, 0.004
    mat, body, geom = _cube_geometry(side, thickness)
    modal_mass = _plate_modal_mass(geom, body, 1, 1)
    plate_hz = _plate_f(mat, geom, 1, 1)
    alpha = _plate_area_mean(geom, 1, 1)
    face = side * side
    inner = side - 2.0 * thickness
    volume = inner ** 3
    air_stiffness = RHO_AIR * C_AIR ** 2 / volume
    air_inertance = RHO_AIR * volume / (3.0 * (volume / inner) ** 2)
    volume_coupling = 6.0 * face * alpha
    expected = math.sqrt(
        (6.0 * modal_mass * (2.0 * math.pi * plate_hz) ** 2
         + air_stiffness * volume_coupling ** 2)
        / (6.0 * modal_mass
           + air_inertance * volume_coupling ** 2)
    ) / (2.0 * math.pi)
    bank = compile_assembly(box_scene(
        dims_m=(side, side, side), thickness_m=thickness, max_modes=12
    )).bank
    nearest = float(bank.frequency_hz[
        np.argmin(np.abs(bank.frequency_hz - expected))
    ])
    assert nearest == pytest.approx(expected, rel=5.0e-3)
