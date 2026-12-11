"""Local rectangular-rim point coordinates share the boundary condensation."""
from __future__ import annotations

import math

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    ElementSpec,
    JunctionSpec,
    PortSpec,
    compile_assembly,
    table_scene,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.contact_patch import (
    patch_factor,
    patch_multiplier,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.constraint_modes import (
    boundary_modes,
    constraint_value,
    settlement_value,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.element_plate import (
    _body_mass,
    _geometry,
    _plate_rows,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.elements import (
    build_component,
)
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)

_DIMS = (0.40, 0.30, 0.004)
_EDGES = {
    "right": (0.20, 0.03, 0.0),
    "left": (-0.20, -0.03, 0.0),
    "top": (0.04, 0.15, 0.0),
    "bottom": (-0.04, -0.15, 0.0),
}


def _point(name="hit", position=_EDGES["right"], radius=0.02):
    return PortSpec(name, "point", position=position,
                    footprint_radius_m=radius)


def _plate(*ports, boundary="simply_supported"):
    return ElementSpec(
        "panel", "plate", "hardwood", _DIMS, boundary=boundary,
        thickness_m=0.004, max_modes=4,
        ports=(PortSpec("middle", "point"),) + ports,
    )


def _named(port, boundary="simply_supported"):
    return build_component(_plate(port, boundary=boundary),
                           frozenset({port.id}))


def _field(spec, port, points):
    mat = resolve_si_material(spec.material)
    mass = _body_mass(mat, spec, spec.thickness_m)
    geom = _geometry(mat, spec, spec.thickness_m, mass)
    rows = _plate_rows(spec, mat, geom, mass)
    modes = boundary_modes(spec, geom, mat, rows, (port,))
    return constraint_value(modes.edges[0], spec.boundary == "clamped",
                            spec.dims_m, points, modes.correction, rows, 0)


@pytest.mark.parametrize("edge", tuple(_EDGES))
@pytest.mark.parametrize("boundary", ["simply_supported", "clamped"])
def test_every_edge_has_a_unit_local_coordinate(edge, boundary):
    port = _point(position=_EDGES[edge])
    component = _named(port, boundary)
    plain = build_component(_plate(port, boundary=boundary))
    assert component.M.shape[0] == plain.M.shape[0] + 1
    mass = math.sqrt(component.modal_inertia[-1].value)
    assert (component.modal_inertia[-1].coordinate,
            component.modal_inertia[-1].unit) == ("length", "kg")
    assert component.port_maps[port.id][-1, 0] * mass == pytest.approx(1.0)
    assert component.labels[-1] == "plate_contact_hit"


@pytest.mark.parametrize("edge", tuple(_EDGES))
def test_the_tangent_bump_is_compact_and_c2(edge):
    position = _EDGES[edge]
    axis = 0 if edge in ("right", "left") else 1
    descriptor = (axis, 1.0, position[1 - axis], 0.02)
    coordinates = np.asarray([position[1 - axis] - 0.02,
                              position[1 - axis] + 0.02])
    values = patch_factor(descriptor, coordinates)
    np.testing.assert_allclose(values, 0.0, atol=1.0e-9)
    center = np.asarray([position[1 - axis]])
    assert patch_factor(descriptor, center)[0] == 1
    tangent = np.asarray([0.5 + center[0] / _DIMS[1 - axis]])
    normal = np.asarray([0.4])
    U, V = (normal, tangent) if axis == 0 else (tangent, normal)
    step = 1.0e-5
    value, bu, bv, buu, bvv = patch_multiplier(descriptor, _DIMS, U, V)
    plus = (U, V + step) if axis == 0 else (U + step, V)
    minus = (U, V - step) if axis == 0 else (U - step, V)
    high = patch_multiplier(descriptor, _DIMS, *plus)[0]
    low = patch_multiplier(descriptor, _DIMS, *minus)[0]
    first, second = (bu, buu) if axis == 1 else (bv, bvv)
    np.testing.assert_allclose(first, (high - low) / (2.0 * step),
                               rtol=1.0e-7, atol=1.0e-12)
    np.testing.assert_allclose(second, (high - 2.0 * value + low) / step ** 2,
                               rtol=1.0e-6)


def test_the_full_condensed_field_is_localized():
    port = _point()
    spec = _plate(port)
    points = np.asarray([port.position, (0.20, -0.12, 0.0),
                         (-0.20, 0.12, 0.0)])
    field = _field(spec, port, points)
    assert abs(field[0]) > 100.0 * max(abs(field[1]), abs(field[2]))
    edge = (0, 1.0, port.position[1], port.footprint_radius_m)
    tangent = np.asarray([[0.20, port.position[1] + 0.021, 0.0]])
    assert settlement_value(edge, False, _DIMS, tangent)[0] == 0.0


def test_contact_ports_activate_a_direct_strike_without_a_junction():
    port = _point()
    bare = AssemblySpec((_plate(port),), ())
    active = AssemblySpec((_plate(port),), (), contact_ports=("panel.hit",))
    plain = compile_assembly(bare)
    struck = compile_assembly(active)
    assert struck.diagnostics.n_coordinates == (
        plain.diagnostics.n_coordinates + 1)
    assert np.all(np.isfinite(struck.bank.frequency_hz))
    assert np.any(struck.bank.per_event_pickup_gains[0] != 0.0)


@pytest.mark.parametrize("kind", ["glue", "spring", "contact"])
def test_binding_junctions_activate_the_same_point_coordinate(kind):
    port = _point()
    stiffness = None if kind == "glue" else 1.0e5
    junction = JunctionSpec("bind", kind, ("panel.hit", "panel.middle"),
                            stiffness_n_m=stiffness)
    spec = AssemblySpec((_plate(port),), (junction,))
    built = build_component(spec.elements[0], frozenset({"hit"}))
    assert built.M.shape[0] == build_component(_plate(port)).M.shape[0] + 1
    assert compile_assembly(spec).diagnostics.n_coordinates == (
        built.M.shape[0])


def test_support_activates_an_explicit_edge_footprint():
    port = _point()
    junction = JunctionSpec("foot", "support", ("panel.hit",),
                            stiffness_n_m=1.0e5)
    spec = AssemblySpec((_plate(port),), (junction,))
    built = build_component(spec.elements[0], frozenset({"hit"}))
    assert built.M.shape[0] == build_component(_plate(port)).M.shape[0] + 1
    assert np.max(np.abs(built.port_maps["hit"])) > 1.0e-12
    compiled = compile_assembly(spec)
    assert compiled.diagnostics.n_coordinates == built.M.shape[0]
    assert np.all(np.isfinite(compiled.bank.frequency_hz))
    assert np.all(compiled.bank.frequency_hz > 0.0)


def test_footprintless_rim_support_is_an_actionable_error():
    port = _point(radius=None)
    junction = JunctionSpec("foot", "support", ("panel.hit",),
                            stiffness_n_m=1.0e5)
    with pytest.raises(
            ValueError,
            match="element 'panel', port 'hit'.*footprint_radius_m"):
        AssemblySpec((_plate(port),), (junction,))


def test_area_support_keeps_its_area_mean_coordinate():
    area = PortSpec("foundation", "area", area_m2=.12)
    spec = _plate(area)
    plain = build_component(spec)
    supported = build_component(spec, frozenset({"foundation"}))
    np.testing.assert_array_equal(supported.M, plain.M)
    np.testing.assert_array_equal(supported.K, plain.K)
    np.testing.assert_array_equal(supported.port_maps["foundation"],
                                  plain.port_maps["foundation"])
    junction = JunctionSpec("foot", "support", ("panel.foundation",),
                            stiffness_n_m=1.0e5)
    assert np.all(np.isfinite(compile_assembly(
        AssemblySpec((spec,), (junction,))).bank.frequency_hz))


def test_multiple_points_and_point_line_co_naming_add_no_duplicates():
    first = _point("first", _EDGES["right"])
    second = _point("second", _EDGES["top"])
    line = PortSpec("edge", "line", position=(0.0, 0.15, 0.0),
                    direction=(1.0, 0.0, 0.0), length_m=0.40)
    spec = _plate(first, second, line)
    component = build_component(spec, frozenset({"first", "second", "edge"}))
    plain = build_component(spec)
    assert component.M.shape[0] == plain.M.shape[0] + 3
    assert component.labels[-3:] == ("plate_contact_first",
                                     "plate_contact_second",
                                     "plate_edge_edge")
    junction = JunctionSpec("bind", "glue",
                            ("panel.first", "panel.middle"))
    bearing = JunctionSpec("rail", "line_support", ("panel.edge",),
                           line_stiffness_n_m2=1.0e5)
    assembly = AssemblySpec((spec,), (junction, bearing),
                            contact_ports=("panel.first", "panel.second"))
    compiled = compile_assembly(assembly)
    assert compiled.diagnostics.n_coordinates == component.M.shape[0]


@pytest.mark.parametrize("position,radius,match", [
    ((0.20, 0.15, 0.0), 0.02, "strictly inside"),
    ((0.20, 0.1499999995, 0.0), 0.02, "strictly inside"),
    ((0.20, 0.03, 0.0), None, "footprint_radius_m"),
    ((0.20, 0.03, 0.0), 0.17, "adjacent corner"),
    ((0.04, 0.15, 0.0), 0.16, "adjacent corner"),
])
def test_invalid_active_footprints_are_rejected(position, radius, match):
    port = _point(position=position, radius=radius)
    with pytest.raises(ValueError, match=match):
        AssemblySpec((_plate(port),), (), contact_ports=("panel.hit",))


@pytest.mark.parametrize("radius", [0.0, -0.01, float("nan"), float("inf")])
def test_footprint_radius_must_be_positive_and_finite(radius):
    with pytest.raises(ValueError, match="positive and finite"):
        AssemblySpec((_plate(_point(radius=radius)),), ())


def test_a_footprint_is_not_a_ring_radius():
    ring = PortSpec("ring", "ring", radius_m=0.02,
                    footprint_radius_m=0.02)
    with pytest.raises(ValueError, match="rectangular plate point"):
        AssemblySpec((_plate(ring),), ())


def test_unnamed_and_interior_points_keep_bit_identical_components():
    port = _point()
    plain = build_component(_plate(port))
    declared = build_component(_plate(port))
    np.testing.assert_array_equal(plain.M, declared.M)
    np.testing.assert_array_equal(plain.port_maps["hit"],
                                  declared.port_maps["hit"])
    interior = _point(position=(0.05, 0.04, 0.0))
    free = build_component(_plate(interior))
    named = build_component(_plate(interior), frozenset({"hit"}))
    np.testing.assert_array_equal(named.M, free.M)
    np.testing.assert_array_equal(named.K, free.K)
    np.testing.assert_array_equal(named.port_maps["hit"],
                                  free.port_maps["hit"])
    bare = compile_assembly(AssemblySpec((_plate(interior),), ()))
    active = compile_assembly(AssemblySpec(
        (_plate(interior),), (), contact_ports=("panel.hit",)))
    np.testing.assert_array_equal(bare.bank.frequency_hz,
                                  active.bank.frequency_hz)
    np.testing.assert_array_equal(bare.bank.radiation_gain,
                                  active.bank.radiation_gain)


def test_support_only_corner_legs_keep_the_table_bank_lazy():
    scene = table_scene()
    compiled = compile_assembly(scene)
    built = sum(build_component(element).M.shape[0]
                for element in scene.elements)
    assert compiled.diagnostics.n_coordinates == built


def test_small_footprint_quadrature_is_converged(monkeypatch):
    from sensetwin.sensors.audio.pbr_engine.physics.graph import contact_patch

    port = _point(radius=0.0002)
    first = _named(port)
    monkeypatch.setattr(contact_patch, "_GAUSS_ORDER", 32)
    second = _named(port)
    np.testing.assert_allclose(first.M, second.M, rtol=1.0e-6, atol=1.0e-14)
    np.testing.assert_allclose(first.K, second.K, rtol=1.0e-6, atol=1.0e-6)
    assert first.modal_inertia[-1].value > 0.0
    assert (first.modal_inertia[-1].coordinate,
            first.modal_inertia[-1].unit) == ("length", "kg")


def test_condensed_matrices_are_passive_and_reciprocal():
    port = _point()
    component = _named(port)
    np.testing.assert_allclose(component.M, component.M.T, atol=1.0e-14)
    np.testing.assert_allclose(component.K, component.K.T, atol=1.0e-14)
    assert np.linalg.eigvalsh(component.M).min() >= -1.0e-12
    assert np.linalg.eigvalsh(component.K).min() >= -1.0e-12
    omega = 2.0 * math.pi * 300.0
    ports = np.hstack((component.port_maps["hit"],
                       component.port_maps["middle"]))
    response = ports.T @ np.linalg.solve(
        component.K - omega ** 2 * component.M,
                                                 ports)
    np.testing.assert_allclose(response, response.T, rtol=1.0e-10,
                               atol=1.0e-12)
