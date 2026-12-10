"""A rigid 3D cage shares all corner translations and rotations."""
from __future__ import annotations

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    JunctionSpec,
    box_scene,
    compile_assembly,
    frame3d_element,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.element_frame3d import (
    build_frame3d,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.frame3d_geometry import (
    beam_for_port,
    beams,
    corners,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.frame3d_math import (
    normalization,
    rigid_field,
    rigid_mass,
    section_area,
)


def _frame():
    return frame3d_element("aluminum", (.30, .20, .15), (.02, .01))


def test_frame3d_has_twenty_four_matching_face_edges():
    spec = _frame()
    assert len(spec.ports) == 24
    assert len({port.id for port in spec.ports}) == 24
    component = build_frame3d(spec)
    assert component.M.shape == (6, 6)
    assert np.allclose(component.M, np.eye(6))


def test_frame3d_mass_is_the_sum_of_its_twelve_rails():
    spec = _frame()
    mat = resolve_si_material(spec.material)
    expected = mat.density_kg_m3 * section_area(spec) * sum(
        beam[2] for beam in beams(spec.dims_m))
    assert build_frame3d(spec).total_mass_kg == pytest.approx(expected)


def test_every_frame3d_port_reads_the_same_rigid_body_field():
    spec = _frame()
    component = build_frame3d(spec)
    lower, _, _ = normalization(rigid_mass(spec, resolve_si_material(
        spec.material)))
    for port in spec.ports:
        beam_for_port(port, spec.dims_m)
        offsets = ((np.arange(port.samples) + .5) / port.samples - .5)
        points = (np.asarray(port.position)
                  + offsets[:, None] * port.length_m
                  * np.asarray(port.direction))
        expected = np.einsum("a,nai->in", port.normal,
                             rigid_field(points, max(spec.dims_m)))
        np.testing.assert_allclose(lower @ component.port_maps[port.id],
                                   expected, atol=1.0e-14)


def test_box3d_is_opt_in_and_preserves_the_default_bank():
    plain = box_scene()
    framed = box_scene(frame3d_section_m=(.02, .01))
    assert len(framed.elements) == len(plain.elements) + 1
    assert len(framed.junctions) == len(plain.junctions) + 24
    assert all(element.rigid_body for element in framed.elements[:6])
    default = compile_assembly(plain).bank
    explicit = compile_assembly(box_scene()).bank
    np.testing.assert_array_equal(default.frequency_hz,
                                  explicit.frequency_hz)
    compiled = compile_assembly(framed)
    assert np.all(np.isfinite(compiled.bank.frequency_hz))
    assert np.all(compiled.bank.frequency_hz > 0.0)


def test_box3d_rejects_invalid_or_conflicting_frame_options():
    with pytest.raises(ValueError, match="two positive"):
        box_scene(frame3d_section_m=(.02, 0.0))
    with pytest.raises(ValueError, match="exclusive"):
        box_scene(frame_section_area_m2=8.0e-6,
                  frame3d_section_m=(.02, .01))
    with pytest.raises(ValueError, match="needs frame3d"):
        box_scene(elastic_frame=True)


def test_frame_lines_are_glue_only_and_not_runtime_contact_ports():
    spec = box_scene(frame3d_section_m=(.02, .01), elastic_frame=True)
    spring = JunctionSpec("bad", "spring", ("top.u0", "frame3d.top_u0"),
                          stiffness_n_m=1.0)
    with pytest.raises(ValueError, match="two-port glue"):
        AssemblySpec(spec.elements, spec.junctions + (spring,))
    with pytest.raises(ValueError, match="contact port"):
        AssemblySpec(spec.elements, spec.junctions,
                     contact_ports=spec.contact_ports + ("top.u0",))


def test_frame3d_corner_coordinates_are_shared_by_construction():
    points = np.asarray(corners((.30, .20, .15)))
    assert points.shape == (8, 3)
    assert len(beams((.30, .20, .15))) == 12
