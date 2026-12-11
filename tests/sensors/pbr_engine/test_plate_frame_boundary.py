"""Plate-side elastic frame_line traces and static boundary coordinates."""
from __future__ import annotations

import math

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    AssemblySpecError,
    ElementSpec,
    JunctionSpec,
    PortSpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.contact_patch import (
    boundary_names,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.element_plate import (
    _body_mass,
    _geometry,
    _plate_rows,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.elements import (
    build_component,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    frame_boundary_modes as frame_modes,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.plate_frame_line import (
    frame_edge,
)

_DIMS = (0.30, 0.20, 0.004)
_ENDPOINT_TRACES = (
    ((1.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
    ((0.0, 1.0, 0.0), (0.0, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ((0.0, 0.0, 1.0), (0.0, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
)


def _edge(name="edge", axis=0, side=-1, sign=1, samples=5):
    position = [0.0, 0.0, 0.0]
    direction = [0.0, 0.0, 0.0]
    position[axis] = side * _DIMS[axis] / 2.0
    direction[1 - axis] = float(sign)
    return PortSpec(name, "frame_line", position=tuple(position),
                    direction=tuple(direction), length_m=_DIMS[1 - axis],
                    samples=samples)


def _spec(*ports, boundary="simply_supported", frame_boundary=True):
    return ElementSpec(
        "panel", "plate", "hardwood", _DIMS, boundary=boundary,
        thickness_m=_DIMS[2], ports=ports or (_edge(),), max_modes=4,
        rigid_body=True, frame_boundary=frame_boundary,
    )


def _build(spec, named=frozenset()):
    return build_component(spec, named)


def _desired_trace(edge):
    t = edge.positions
    h00 = 2 * t ** 3 - 3 * t ** 2 + 1
    h10 = t ** 3 - 2 * t ** 2 + t
    h01 = -2 * t ** 3 + 3 * t ** 2
    h11 = t ** 3 - t ** 2
    w = 0.003 * h00 - 0.002 * h01 + edge.length * (
        0.04 * h10 - 0.03 * h11)
    slope = 0.005 * (6 * t ** 2 - 6 * t) / edge.length
    slope += 0.04 * (3 * t ** 2 - 4 * t + 1)
    slope -= 0.03 * (3 * t ** 2 - 2 * t)
    twist = 0.02 * (1 - t) - 0.01 * t
    return np.column_stack((w, slope, twist)).ravel()


def test_cubic_displacement_and_linear_twist_are_reproduced():
    edge = frame_edge(_edge(), _DIMS)
    component = _build(_spec(), frozenset({"edge"}))
    trace = component.port_maps["edge"][-6:]
    desired = _desired_trace(edge)
    coordinates = np.linalg.lstsq(trace.T, desired, rcond=None)[0]
    np.testing.assert_allclose(trace.T @ coordinates, desired,
                               rtol=1.0e-12, atol=1.0e-14)


@pytest.mark.parametrize("channel", range(len(frame_modes.CHANNELS)))
def test_endpoint_values_slopes_and_twist(channel):
    edge = frame_edge(_edge(), _DIMS)
    trace = frame_modes.boundary_trace(
        edge, channel, _DIMS, np.zeros((0, 6)), (), 0, False,
        positions=(0.0, 1.0))
    expected = np.asarray(_ENDPOINT_TRACES[channel])
    np.testing.assert_allclose(trace.reshape(2, 3), expected, atol=1.0e-14)


@pytest.mark.parametrize("axis,side,sign", [(0, -1, 1), (0, 1, -1),
                                            (1, -1, -1), (1, 1, 1)])
def test_base_rigid_traces_include_heave_tilts_and_derivatives(axis, side,
                                                               sign):
    spec = _spec(_edge(axis=axis, side=side, sign=sign))
    component = _build(spec)
    edge = frame_edge(spec.ports[0], _DIMS)
    mass = component.total_mass_kg
    tilt = math.sqrt(mass / 3.0)
    expected = np.zeros((3, edge.port.samples, 3))
    expected[0, :, 0] = 1.0 / math.sqrt(mass)
    expected[0, :, 1:] = 0.0
    for row, coordinate in ((1, 0), (2, 1)):
        expected[row, :, 0] = 2 * edge.points[:, coordinate] / (
            _DIMS[coordinate] * tilt)
        expected[row, :, 1] = 2 * edge.tangent[coordinate] / (
            _DIMS[coordinate] * tilt)
        expected[row, :, 2] = 2 * edge.normal[coordinate] / (
            _DIMS[coordinate] * tilt)
    actual = component.port_maps["edge"][:3].reshape(3, -1, 3)
    np.testing.assert_allclose(actual, expected, rtol=1.0e-13, atol=1.0e-15)


@pytest.mark.parametrize("boundary", ["simply_supported", "clamped"])
def test_base_bending_derivative_signs(boundary):
    spec = _spec(_edge(axis=0, side=-1), boundary=boundary)
    component = _build(spec)
    mat = resolve_si_material(spec.material)
    mass = _body_mass(mat, spec, spec.thickness_m)
    geom = _geometry(mat, spec, spec.thickness_m, mass)
    rows = _plate_rows(spec, mat, geom, mass)
    edge = frame_edge(spec.ports[0], _DIMS)
    actual = component.port_maps["edge"][3]
    if boundary == "clamped":
        np.testing.assert_allclose(actual, 0.0, atol=1.0e-14)
        return
    m, n, _, modal_mass = rows[0]
    slope = np.zeros_like(edge.positions)
    twist = -m * math.pi * np.sin(n * math.pi * edge.positions) / _DIMS[0]
    expected = np.column_stack((np.zeros_like(slope), slope, twist))
    np.testing.assert_allclose(actual.reshape(-1, 3), expected /
                               math.sqrt(modal_mass), atol=1.0e-13)


def test_each_named_edge_adds_six_condensed_coordinates():
    spec = _spec(_edge("left"), _edge("bottom", axis=1, side=-1))
    free = _build(spec)
    named = _build(spec, frozenset({"left", "bottom"}))
    count = named.M.shape[0] - free.M.shape[0]
    assert count == 12
    assert named.port_maps["left"].shape == (named.M.shape[0], 15)
    assert named.port_maps["bottom"].shape == (named.M.shape[0], 15)
    assert named.labels[-12:] == tuple(
        f"plate_frame_condensed_{index}" for index in range(12))
    assert len(named.modal_inertia) == named.M.shape[0]
    assert all(record.coordinate == "length" and record.unit == "kg"
               for record in named.modal_inertia)
    assert np.all(np.linalg.eigvalsh(named.M) > 0.0)
    assert np.min(np.linalg.eigvalsh(named.K)) > -1.0e-7
    twist = named.K[-2:, -2:]
    assert np.all(np.isfinite(twist))
    assert np.min(np.linalg.eigvalsh(twist)) > 0.0


def test_four_named_edges_have_full_rank_positive_mass():
    ports = (_edge("left"), _edge("right", side=1),
             _edge("bottom", axis=1), _edge("top", axis=1, side=1))
    spec = _spec(*ports)
    free = _build(spec)
    named = _build(spec, frozenset({port.id for port in ports}))
    assert named.M.shape[0] == free.M.shape[0] + 24
    assert np.linalg.matrix_rank(named.M) == named.M.shape[0]
    assert np.min(np.linalg.eigvalsh(named.M)) > 0.0
    for port in ports:
        assert named.port_maps[port.id].shape == (named.M.shape[0], 15)


def test_frame_aperture_has_one_finite_full_field_per_coordinate():
    component = _build(_spec(), frozenset({"edge"}))
    for gains in (component.aperture.gain_at(500.0),
                  component.aperture.gain_modal()):
        assert gains.shape == (component.M.shape[0],)
        assert np.all(np.isfinite(gains))
    assert np.any(np.abs(component.aperture.gain_at(500.0)[-6:]) > 0.0)


@pytest.mark.parametrize("legacy", [
    PortSpec("old", "line", position=(-0.15, 0.0, 0.0),
             direction=(0.0, 1.0, 0.0), length_m=0.20),
    PortSpec("old", "point", position=(-0.15, 0.0, 0.0),
             footprint_radius_m=0.02),
])
def test_mixing_frame_and_legacy_boundary_coordinates_is_rejected(legacy):
    spec = _spec(_edge(), legacy, frame_boundary=False)
    with pytest.raises(AssemblySpecError, match="cannot be mixed"):
        _build(spec, frozenset({"edge", "old"}))


def test_interior_points_and_frame_boundary_suppressed_lines_are_fine():
    interior = PortSpec("middle", "point")
    legacy = PortSpec("old", "line", position=(-0.15, 0.0, 0.0),
                      direction=(0.0, 1.0, 0.0), length_m=0.20)
    spec = _spec(_edge(), interior, legacy)
    component = _build(spec, frozenset({"edge", "middle", "old"}))
    free = _build(spec)
    assert component.M.shape[0] == free.M.shape[0] + 6
    assert component.port_maps["middle"].shape[1] == 1


def test_legacy_unnamed_and_named_banks_keep_their_shapes():
    line = PortSpec("old", "line", position=(-0.15, 0.0, 0.0),
                    direction=(0.0, 1.0, 0.0), length_m=0.20)
    point = PortSpec("rim", "point", position=(-0.15, 0.0, 0.0),
                     footprint_radius_m=0.02)
    spec = _spec(line, point, frame_boundary=False)
    free = _build(spec)
    assert _build(spec, frozenset()).M.shape[0] == free.M.shape[0]
    named = _build(spec, frozenset({"old", "rim"}))
    assert named.M.shape[0] == free.M.shape[0] + 2
    assert named.port_maps["old"].shape[1] == line.samples
    assert named.port_maps["rim"].shape[1] == 1


def test_glue_activates_frame_line_boundary_names():
    first = _spec(_edge("edge"))
    second = _spec(_edge("edge"))
    second = ElementSpec("other", "plate", "hardwood", _DIMS,
                         thickness_m=_DIMS[2], ports=second.ports,
                         rigid_body=True, frame_boundary=True, max_modes=4)
    glue = JunctionSpec("weld", "glue", ("panel.edge", "other.edge"))
    names = boundary_names(AssemblySpec((first, second), (glue,)))
    assert names == {"panel": frozenset({"edge"}),
                     "other": frozenset({"edge"})}
