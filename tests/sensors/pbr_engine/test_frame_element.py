"""A rigid frame gives all four edges one affine normal-motion field."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    ElementSpec,
    JunctionSpec,
    ModalInertia,
    PortSpec,
    box_scene,
    compile_assembly,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.element_frame import (
    _shapes,
    build_frame,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.element_plate import (
    _line_points,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.elements import (
    build_component,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.scene_frame import (
    frame_element,
)


def _frame():
    return frame_element("aluminum", 0.30, 0.20, 0.004)


def _values(records):
    assert all(isinstance(record, ModalInertia) for record in records)
    assert all(record.coordinate == "length" and record.unit == "kg"
               for record in records)
    return np.asarray([record.value for record in records])


def test_frame_mass_comes_from_its_rectangular_section():
    spec = _frame()
    component = build_frame(spec)
    mat = resolve_si_material("aluminum")
    perimeter = 2.0 * (spec.dims_m[0] + spec.dims_m[1])
    expected = mat.density_kg_m3 * perimeter * spec.dims_m[2] ** 2
    assert component.total_mass_kg == pytest.approx(expected, rel=1.0e-14)
    assert np.all(np.diag(component.M) == 1.0)
    assert np.all(_values(component.modal_inertia) > 0.0)


def test_every_edge_samples_the_same_affine_field():
    spec = _frame()
    component = build_frame(spec)
    scale = np.sqrt(_values(component.modal_inertia))
    for port in spec.ports:
        physical = component.port_maps[port.id] * scale[:, None]
        expected = _shapes(_line_points(port), spec.dims_m).T
        np.testing.assert_allclose(physical, expected, atol=1.0e-14)


def test_four_edge_glues_share_one_affine_motion():
    frame = _frame()
    plate = ElementSpec(
        "plate", "plate", "hardwood", (0.30, 0.20, 0.004),
        thickness_m=0.004, rigid_body=True, frame_boundary=True, max_modes=4,
        ports=(PortSpec("middle", "point"),) + frame.ports,
    )
    frame_component = build_frame(frame)
    built = build_component(plate)
    plate_scale = np.sqrt(_values(built.modal_inertia[:3]))
    frame_scale = np.sqrt(_values(frame_component.modal_inertia))
    for port in frame.ports:
        np.testing.assert_allclose(
            built.port_maps[port.id][:3] * plate_scale[:, None],
            frame_component.port_maps[port.id] * frame_scale[:, None],
            atol=1.0e-14,
        )
    joints = tuple(JunctionSpec(f"edge_{port.id}", "glue",
                                (f"plate.{port.id}", f"frame.{port.id}"))
                   for port in frame.ports)
    spec = AssemblySpec((plate, frame), joints,
                        contact_ports=("plate.middle",))
    compiled = compile_assembly(spec)
    assert compiled.diagnostics.n_coordinates == built.M.shape[0] + 3
    assert np.all(np.isfinite(compiled.bank.frequency_hz))
    assert np.all(compiled.bank.frequency_hz > 0.0)


def test_frame_section_area_sets_its_physical_mass():
    frame = frame_element("aluminum", .30, .20, .004,
                          section_area_m2=8.0e-6)
    component = build_frame(frame)
    mat = resolve_si_material("aluminum")
    expected = mat.density_kg_m3 * 2.0 * (.30 + .20) * 8.0e-6
    assert component.total_mass_kg == pytest.approx(expected, rel=1.0e-14)


@pytest.mark.parametrize("area", [0.0, -1.0, float("nan"), float("inf")])
def test_frame_section_area_must_be_positive_and_finite(area):
    with pytest.raises(ValueError, match="section_area_m2"):
        AssemblySpec((frame_element(
            "aluminum", .30, .20, .004, section_area_m2=area),), ())


def test_section_area_belongs_only_to_a_frame():
    plate = ElementSpec("panel", "plate", "hardwood", (.3, .2, .004),
                        thickness_m=.004, section_area_m2=8.0e-6)
    with pytest.raises(ValueError, match="only a frame"):
        AssemblySpec((plate,), ())


def test_plate_rigid_mass_override_changes_supported_modes():
    plate = ElementSpec(
        "plate", "plate", "hardwood", (0.30, 0.20, 0.004),
        thickness_m=0.004, rigid_body=True, max_modes=2,
        ports=(PortSpec("foot", "point", position=(0.0, 0.0, 0.0)),),
    )
    joint = JunctionSpec("foot", "support", ("plate.foot",),
                         stiffness_n_m=1.0e6)
    light = compile_assembly(AssemblySpec(
        (replace(plate, rigid_mass_kg=1.0),), (joint,)))
    heavy = compile_assembly(AssemblySpec(
        (replace(plate, rigid_mass_kg=4.0),), (joint,)))
    assert heavy.bank.frequency_hz[0] == pytest.approx(
        light.bank.frequency_hz[0] / 2, rel=.05)
    built = build_component(replace(plate, rigid_mass_kg=4.0))
    np.testing.assert_allclose(_values(built.modal_inertia[:3]),
                               [4.0, 4.0 / 3.0, 4.0 / 3.0])


def test_box_frame_is_opt_in_and_preserves_the_default_bank():
    plain = box_scene()
    explicit_default = box_scene(frame_section_area_m2=None)
    assert explicit_default == plain
    framed = box_scene(frame_section_area_m2=8.0e-6)
    assert len(framed.elements) == len(plain.elements) + 1
    assert len(framed.junctions) == len(plain.junctions) + 4
    top = next(element for element in framed.elements if element.id == "top")
    assert top.rigid_body and top.frame_boundary
    default_bank = compile_assembly(plain).bank
    framed_bank = compile_assembly(framed).bank
    assert not np.array_equal(default_bank.frequency_hz,
                              framed_bank.frequency_hz)
    explicit_bank = compile_assembly(explicit_default).bank
    np.testing.assert_array_equal(default_bank.frequency_hz,
                                  explicit_bank.frequency_hz)


def test_a_supported_planar_frame_loads_the_top_panel():
    framed = box_scene(frame_section_area_m2=8.0e-6)
    supported = AssemblySpec(
        framed.elements,
        framed.junctions + (JunctionSpec(
            "foot", "line_support", ("frame.top",),
            line_stiffness_n_m2=1.0e7),),
        contact_ports=framed.contact_ports,
    )
    free = compile_assembly(framed)
    loaded = compile_assembly(supported)
    assert not np.array_equal(free.bank.frequency_hz,
                              loaded.bank.frequency_hz)
    assert np.max(np.abs(loaded.bank.per_event_pickup_gains)) > 1.0e-12
    assert np.all(np.isfinite(loaded.bank.radiation_gain))


def test_a_frame_requires_all_four_matching_edges():
    frame = _frame()
    with pytest.raises(ValueError, match="four named"):
        build_frame(ElementSpec(
            frame.id, frame.kind, frame.material, frame.dims_m,
            ports=frame.ports[:-1],
        ))


def test_corner_displacement_and_gradient_are_unique():
    dims = np.asarray([0.30, 0.20, 0.004])
    corners = np.asarray([[-0.15, -0.10], [0.15, -0.10],
                          [0.15, 0.10], [-0.15, 0.10]])
    values = _shapes(corners, dims)
    np.testing.assert_allclose(values[:, 0], [1.0, 1.0, 1.0, 1.0])
    np.testing.assert_allclose(values[:, 1], [-1.0, 1.0, 1.0, -1.0])
    np.testing.assert_allclose(values[:, 2], [-1.0, -1.0, 1.0, 1.0])
    step = 1.0e-6
    for corner in corners:
        dx = (_shapes(corner + [step, 0.0], dims)
              - _shapes(corner - [step, 0.0], dims)) / (2.0 * step)
        dy = (_shapes(corner + [0.0, step], dims)
              - _shapes(corner - [0.0, step], dims)) / (2.0 * step)
        np.testing.assert_allclose(dx[0], [0.0, 2.0 / dims[0], 0.0])
        np.testing.assert_allclose(dy[0], [0.0, 0.0, 2.0 / dims[1]])
