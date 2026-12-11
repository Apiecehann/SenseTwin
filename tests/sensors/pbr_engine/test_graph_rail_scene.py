"""The rail scenes: a free slab, its baseplate and the bench beneath them."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

import group_cases as cases
from sensetwin.sensors.audio.pbr_engine.core.constants import (
    AIR_IMPEDANCE,
    PI,
    STANDARD_GRAVITY,
)
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.bodies import (
    BodyGeometrySpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    baseplate_scene,
    body_scene,
    compile_assembly,
    rail_bench_scene,
    rail_scene,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.body_scene import (
    BodyContext,
    contact_points,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.contact_patch import (
    boundary_names,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.elements import (
    build_component,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.junctions import (
    build_junctions,
)
from sensetwin.sensors.audio.pbr_engine.physics.group import (
    Group,
    compile_group_plan,
    compose_group,
)
from sensetwin.sensors.audio.pbr_engine.physics.group.rail import (
    rail_binding,
)
from sensetwin.sensors.audio.pbr_engine.render.rigid.pulse import (
    RigidPulseMixin,
)


def _event():
    return SimpleNamespace(
        time_s=0.005, energy_j=0.01, v_impact_m_s=1.0, tau_c_s=0.0003
    )


def _rail_body():
    wood = resolve_si_material("hardwood")
    return BodyGeometrySpec(
        wood.name, "flat_plate", 0.44928, (0.24, 0.16, 0.018), 0.018,
        "rail_supported", rail_spacing_m=0.17, rail_radius_m=0.008,
        fixture_mass_kg=4.87, fixture_footprint_m=(0.3, 0.23),
        fixture_thickness_m=0.008, fixture_offset_m=(0.0, 0.1),
        flexural_modulus_pa=1.2e9,
    )


def _bench():
    wood = resolve_si_material("hardwood")
    return BodyGeometrySpec(wood.name, "flat_table", 34.56,
                            (1.2, 0.8, 0.05))


def _slab_spec():
    body = _rail_body()
    context = BodyContext(
        geom=body, mat=resolve_si_material(body.material),
        points=contact_points(body, None), support_table=_bench(),
        resolved_contact=True, bound=True,
    )
    return body_scene.body_spec(context)


def _binding():
    body = _rail_body()
    return rail_binding(_slab_spec(), body, _bench(),
                        resolve_si_material("hardwood"), 0.45)


def test_the_slab_is_a_free_plate_with_two_interior_lines():
    spec = rail_scene()
    assert spec.name == "rail_supported"
    rail = [port for port in spec.elements[0].ports
            if port.id.startswith("rail_")]
    assert [port.id for port in rail] == ["rail_left", "rail_right"]
    assert all(port.length_m == pytest.approx(0.30) for port in rail)
    assert all(port.line_stiffness_n_m2 > 0.0 for port in rail)
    assert spec.contact_ports == ("plate.p0",)


def test_the_slab_publishes_line_stiffness_density():
    spec = rail_scene()
    element = spec.elements[0]
    mat = resolve_si_material(element.material)
    width = element.dims_m[1]
    thickness = element.dims_m[2]
    mass = mat.density_kg_m3 * math.prod(element.dims_m)
    preload = mass * STANDARD_GRAVITY / 2.0
    radial = mat.youngs_pa * 0.092 / (1.0 - mat.poisson ** 2 * 0.092)
    half_width = math.sqrt(
        4.0 * preload * 0.005 / (PI * radial * width)
    )
    total = PI * width * radial / (
        2.0 * math.log1p(4.0 * thickness / half_width)
    )
    rail = next(port for port in element.ports if port.id == "rail_left")
    assert rail.line_stiffness_n_m2 == pytest.approx(total / width)


def test_the_slab_names_four_free_edge_coordinates():
    spec = rail_scene()
    element = spec.elements[0]
    rims = {port.id: port for port in element.ports
            if port.id.startswith("rim_")}
    assert set(rims) == {
        "rim_left", "rim_right", "rim_bottom", "rim_top",
    }
    half_l, half_w = np.asarray(element.dims_m[:2]) / 2.0
    assert rims["rim_left"].position[0] == pytest.approx(-half_l)
    assert rims["rim_right"].position[0] == pytest.approx(half_l)
    assert rims["rim_bottom"].position[1] == pytest.approx(-half_w)
    assert rims["rim_top"].position[1] == pytest.approx(half_w)
    assert all(port.kind == "line" for port in rims.values())
    named = boundary_names(spec)["plate"]
    assert frozenset(rims) <= named
    component = build_component(element, named)
    assert component.labels[-4:] == tuple(
        f"plate_edge_{port.id}" for port in element.ports
        if port.id.startswith("rim_")
    )


def test_independent_boundary_coordinates_carry_mass_and_port_motion():
    from rail_reference import Plate, WOOD

    slab = Plate(WOOD, (.24, .16, .018), edges=True)
    stiffness, mass = slab.matrices()
    assert slab.size == 19
    np.testing.assert_allclose(mass, mass.T)
    np.testing.assert_allclose(stiffness, stiffness.T)
    assert np.all(np.linalg.eigvalsh(mass) > 0.)
    assert np.count_nonzero(mass[:3, -4:]) == 0.
    assert np.any(mass[3:-4, -4:] != 0.)
    np.testing.assert_allclose(stiffness[:-4, -4:], 0.)
    points = np.array([[.12, 0., 0.], [0., -.08, 0.]])
    maps = slab.coordinate_map(points)
    assert maps.shape == (2, 19)
    scale = slab.boundary.scale
    np.testing.assert_allclose(maps[0, -4:-2], [0., 1/scale[1]],
                               atol=1.e-12)
    np.testing.assert_allclose(maps[1, -2:], [1/scale[2], 0.], atol=1.e-12)


def test_the_free_edge_junctions_add_no_physical_matrices():
    spec = rail_scene()
    element = spec.elements[0]
    named = boundary_names(spec)["plate"]
    component = build_component(element, named)
    block = build_junctions(spec, [component], {element.id: 0})
    assert len(block.rows) == 4
    assert all(np.count_nonzero(row) == 0 for row in block.rows)
    for matrix in (block.M, block.K, block.D):
        assert np.count_nonzero(matrix) == 0


def test_the_slab_lines_are_inside_the_plate_not_on_its_rim():
    """A line on the rim is a node of every plate mode, so it carries no
    work. The rail lines sit inside the plate by construction."""
    spec = rail_scene()
    half = spec.elements[0].dims_m[0] / 2.0
    line = next(port for port in spec.elements[0].ports
                if port.id == "rail_left")
    assert abs(line.position[0]) < half


def test_the_baseplate_states_a_stiff_top_line_and_a_soft_foot_line():
    spec = baseplate_scene(preload_n=25.0)
    ports = {port.id: port for port in spec.elements[0].ports}
    assert ports["top_left"].line_stiffness_n_m2 is None
    assert ports["foot_left"].line_stiffness_n_m2 > 0.0
    assert spec.support_ports == (
        "plate.top_left", "plate.top_right",
        "plate.foot_left", "plate.foot_right",
    )


def test_the_bench_opens_the_rail_lines_away_from_its_rim():
    spec = rail_bench_scene()
    ports = {port.id: port for port in spec.elements[0].ports}
    assert "plate.rail_left" in spec.support_ports
    half = spec.elements[0].dims_m[0] / 2.0
    assert abs(ports["rail_left"].position[0]) < half


def test_the_rail_lines_must_fit_the_baseplate():
    with pytest.raises(ValueError):
        baseplate_scene(footprint_m=(0.1, 0.1), span_m=0.17,
                        preload_n=25.0)
    with pytest.raises(ValueError):
        baseplate_scene(footprint_m=(0.3, 0.23), width_m=0.3,
                        preload_n=25.0)


def test_the_slab_rejects_an_invalid_bearing():
    with pytest.raises(ValueError):
        rail_scene(rail_radius_m=0.0)
    with pytest.raises(ValueError):
        rail_scene(rail_spacing_m=-0.1)


def test_every_scene_bank_is_finite_and_passive():
    for spec in (rail_scene(), baseplate_scene(preload_n=25.0),
                 rail_bench_scene()):
        bank = compile_assembly(spec).bank
        assert np.all(np.isfinite(bank.frequency_hz))
        assert np.all(bank.frequency_hz > 0.0)
        gamma = np.log(1000.0) / bank.rt60_s
        radiated = 4.0 * np.pi * bank.radiation_magnitude ** 2 / AIR_IMPEDANCE
        assert np.all(radiated <= 2.0 * bank.mass_kg * gamma + 1.0e-9)


def test_the_three_objects_are_one_group():
    objects, holds = _binding()
    assert [member.id for member in objects] == ["b", "baseplate", "bench"]
    assert [hold.port_b for hold in holds] == [
        "b.plate.rail_left", "b.plate.rail_right",
        "baseplate.plate.foot_left", "baseplate.plate.foot_right",
    ]
    plan = compile_group_plan(
        objects, holds, preloads=cases.measured_preloads(objects, holds),
    )
    assert len(plan.groups) == 1
    group = plan.groups[0]
    assert group.group.id == "b+baseplate+bench"
    assert len(group.group.contacts) == 4
    bank = group.compiled.bank
    assert bank.frequency_hz.size > 0
    assert np.all(np.isfinite(bank.frequency_hz))
    assert np.all(np.isfinite(bank.radiation_gain))


def test_the_group_contacts_are_line_springs():
    objects, holds = _binding()
    plan = compile_group_plan(
        objects, holds, preloads=cases.measured_preloads(objects, holds),
    )
    spec = compose_group(plan.groups[0].group)
    kinds = [junction.kind for junction in spec.junctions]
    assert kinds.count("line_contact") == 4
    assert "line_support" not in kinds


def test_the_line_springs_add_and_extend_the_assembled_modes():
    objects, holds = _binding()
    plan = compile_group_plan(
        objects, holds, preloads=cases.measured_preloads(objects, holds),
    )
    supported = plan.groups[0].compiled.bank
    free = compile_assembly(compose_group(Group(
        "rail", objects, ()))).bank
    assert supported.frequency_hz.size > free.frequency_hz.size
    assert supported.frequency_hz[-1] > free.frequency_hz[-1]


def test_the_group_bank_renders_finite_pressure():
    objects, holds = _binding()
    plan = compile_group_plan(
        objects, holds, preloads=cases.measured_preloads(objects, holds),
    )
    bank = plan.groups[0].compiled.bank
    mat = resolve_si_material("hardwood")
    audio = RigidPulseMixin._render_modal_impacts(
        bank, [_event()], 4800, 0.05, mat, mat
    )
    assert np.all(np.isfinite(audio))
    assert float(np.max(np.abs(audio))) > 0.0
