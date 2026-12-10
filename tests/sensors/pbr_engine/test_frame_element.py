"""A rigid frame gives all four edges one affine normal-motion field."""
from __future__ import annotations

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    ElementSpec,
    JunctionSpec,
    PortSpec,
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


def test_frame_mass_comes_from_its_rectangular_section():
    spec = _frame()
    component = build_frame(spec)
    mat = resolve_si_material("aluminum")
    perimeter = 2.0 * (spec.dims_m[0] + spec.dims_m[1])
    expected = mat.density_kg_m3 * perimeter * spec.dims_m[2] ** 2
    assert component.total_mass_kg == pytest.approx(expected, rel=1.0e-14)
    assert np.all(np.diag(component.M) == 1.0)
    assert np.all(np.asarray(component.modal_mass_kg) > 0.0)


def test_every_edge_samples_the_same_affine_field():
    spec = _frame()
    component = build_frame(spec)
    scale = np.sqrt(np.asarray(component.modal_mass_kg))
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
    plate_scale = np.sqrt(np.asarray(built.modal_mass_kg[:3]))
    frame_scale = np.sqrt(np.asarray(frame_component.modal_mass_kg))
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
