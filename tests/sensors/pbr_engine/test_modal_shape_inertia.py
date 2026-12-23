"""Independent shape-integral checks for graph modal inertia and ports."""
from __future__ import annotations

import math

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import PI
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    ElementSpec, PortSpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.elements import (
    build_component,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.shapes import (
    beam_shape, disk_shape,
)


def _disk(boundary):
    radius, thickness = 0.08, 0.003
    spec = ElementSpec(
        "disk", "plate", "hardwood", (radius, radius, thickness),
        boundary=boundary, thickness_m=thickness, planform="circular",
        max_modes=2,
        ports=(PortSpec("center", "point"),
               PortSpec("rim", "point", position=(radius, 0.0, 0.0))),
    )
    return spec, build_component(spec)


def _disk_mean_square(boundary, index):
    nodes, weights = np.polynomial.legendre.leggauss(512)
    radius = (nodes+1.0)/2.0
    shape = np.asarray([disk_shape(index, value, boundary)
                        for value in radius])
    return float(np.sum(weights*radius*shape**2))


@pytest.mark.parametrize("boundary", ["simply_supported", "clamped"])
def test_circular_plate_inertia_matches_independent_area_integral(boundary):
    spec, component = _disk(boundary)
    mat = resolve_si_material(spec.material)
    total = mat.density_kg_m3*PI*spec.dims_m[0]**2*spec.dims_m[2]
    expected = np.asarray([
        total*_disk_mean_square(boundary, index) for index in range(2)
    ])
    actual = np.asarray([row.value for row in component.modal_inertia])
    np.testing.assert_allclose(actual, expected, rtol=1.0e-12)
    aperture_mass = np.asarray([row[1] for row in component.aperture.rows])
    np.testing.assert_allclose(aperture_mass, expected, rtol=1.0e-12)


def _shell():
    spec = ElementSpec(
        "wall", "shell", "hardwood", (0.08, 0.12, 0.003),
        boundary="free", thickness_m=0.003, max_modes=10,
        ports=(PortSpec("point", "point", position=(0.08, 0.0, 0.06)),
               PortSpec("ring", "ring", position=(0.0, 0.0, 0.0),
                        radius_m=0.08, samples=16)),
    )
    return spec, build_component(spec)


def test_shell_ring_and_axial_inertia_match_independent_integrals():
    spec, component = _shell()
    mat = resolve_si_material(spec.material)
    total = mat.density_kg_m3*2*PI*0.08*0.12*0.003
    expected = np.r_[np.full(5, total/2.0), np.full(5, total/4.0)]
    actual = np.asarray([row.value for row in component.modal_inertia])
    np.testing.assert_allclose(actual, expected, rtol=1.0e-12)
    np.testing.assert_allclose(component.port_maps["ring"][5:, 0], 0.0,
                               atol=1.0e-15)


def _cap():
    radius, height, thickness = 0.08, 0.04, 0.004
    spec = ElementSpec(
        "bowl", "cap", "ceramic", (radius, height, thickness),
        boundary="free", thickness_m=thickness, max_modes=11,
        ports=(PortSpec("point", "point", position=(radius, 0.0, height)),
               PortSpec("ring", "ring", position=(0.0, 0.0, height),
                        radius_m=radius, samples=16)),
    )
    return spec, build_component(spec)


def _cap_mean_square(order, axial, radius, height):
    cap = (radius**2+height**2)/(2.0*height)
    lip = 2.0*math.atan(height/radius)
    nodes, weights = np.polynomial.legendre.leggauss(512)
    phi = (nodes+1.0)*lip/2.0
    z = cap*(1.0-np.cos(phi))
    shape = np.sin(phi)**order
    if axial:
        shape = shape*np.sin(PI*z/height)
    angular = 1.0 if order == 0 else 0.5
    return angular*np.sum(weights*(lip/2.0)*np.sin(phi)*shape**2)/(
        1.0-math.cos(lip))


def test_cap_inertia_and_ports_share_the_aperture_shape():
    spec, component = _cap()
    mat = resolve_si_material(spec.material)
    radius, height, thickness = spec.dims_m
    cap = (radius**2+height**2)/(2.0*height)
    total = mat.density_kg_m3*2*PI*cap*height*thickness
    expected = np.asarray([
        total*_cap_mean_square(
            int(face.order[0]), bool(face.order[1]), radius, height)
        for face in component.faces
    ])
    records = np.asarray([row.value for row in component.modal_inertia])
    np.testing.assert_allclose(records, expected, rtol=1.0e-11)
    breath = component.labels.index("axisymmetric")
    assert component.port_maps["point"][breath, 0] == pytest.approx(
        1.0/math.sqrt(total))
    np.testing.assert_allclose(
        component.port_maps["ring"][breath], 1.0/math.sqrt(total))
    _assert_lip(component, radius, height, records)


def _assert_lip(component, radius, height, records):
    sin_lip = 2.0*radius*height/(radius**2+height**2)
    axial = np.equal(component.labels, "axial_shell")
    np.testing.assert_allclose(component.port_maps["point"][axial], 0,
                               atol=1.e-14)
    for index in np.flatnonzero(np.equal(component.labels, "shell")):
        order = int(component.faces[index].order[0])
        assert component.port_maps["point"][index, 0] == pytest.approx(
            sin_lip**order/math.sqrt(records[index]))


def _beam(boundary="clamped", basis="bending", port_x=0.0):
    spec = ElementSpec(
        "beam", "beam", "hardwood", (0.30, 0.02, 0.004),
        boundary=boundary, beam_basis=basis, max_modes=3,
        ports=(PortSpec("port", "point", position=(port_x, 0.0, 0.0)),),
    )
    return spec, build_component(spec)


@pytest.mark.parametrize("boundary,basis,factor", [
    ("clamped", "bending", 1.0),
    ("simply_supported", "bending", 0.5),
    ("free", "bending", 1.0),
    ("clamped", "axial", 0.5),
])
def test_beam_inertia_matches_independent_shape_integral(
        boundary, basis, factor):
    spec, component = _beam(boundary, basis)
    mat = resolve_si_material(spec.material)
    total = mat.density_kg_m3*math.prod(spec.dims_m)
    count = len(component.modal_inertia)
    expected = np.full(count, total*factor)
    actual = np.asarray([row.value for row in component.modal_inertia])
    np.testing.assert_allclose(actual, expected, rtol=1.0e-12)
    nodes, weights = np.polynomial.legendre.leggauss(512)
    position = (nodes+1.0)/2.0
    for index in range(count):
        shape = np.asarray([
            beam_shape(value, boundary, basis, index) for value in position
        ])
        mean = float(np.sum(weights*shape**2)/2.0)
        assert actual[index] == pytest.approx(total*mean, rel=1.0e-11)


def test_clamped_beam_uses_beam_scale_and_centered_port_coordinate():
    spec, component = _beam(port_x=0.0)
    mat = resolve_si_material(spec.material)
    scale = mat.wave_speed_m_s*0.004/math.sqrt(12.0)
    expected = scale*(4.730040744862704/0.30)**2/(2.0*PI)
    assert math.sqrt(component.K[0, 0])/(2.0*PI) == pytest.approx(
        expected, rel=1.0e-12)
    assert component.port_maps["port"][0, 0] > 0.0
    _, endpoint = _beam(port_x=0.15)
    assert endpoint.port_maps["port"][0, 0] == pytest.approx(0.0, abs=1e-15)
