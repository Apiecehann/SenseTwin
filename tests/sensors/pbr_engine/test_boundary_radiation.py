"""Boundary ports and radiation read static correction, not inertia."""
from __future__ import annotations

import math

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import RHO_AIR
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.constraint_modes import (
    boundary_modes,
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
from sensetwin.sensors.audio.pbr_engine.physics.modal.shapes import plate_shape
from sensetwin.sensors.audio.pbr_engine.physics.radiation import _kernel


def _case(boundary="simply_supported"):
    from sensetwin.sensors.audio.pbr_engine.physics.graph import (
        ElementSpec,
        PortSpec,
    )

    spec = ElementSpec(
        "panel", "plate", "hardwood", (0.30, 0.20, 0.004),
        boundary=boundary, thickness_m=0.004,
        ports=(
            PortSpec("middle", "point"),
            PortSpec("edge", "line", position=(0.0, 0.10, 0.0),
                     direction=(1.0, 0.0, 0.0), length_m=0.30),
        ),
        max_modes=4,
    )
    mat = resolve_si_material(spec.material)
    mass = _body_mass(mat, spec, spec.thickness_m)
    geom = _geometry(mat, spec, spec.thickness_m, mass)
    rows = _plate_rows(spec, mat, geom, mass)
    ports = (spec.ports[1],)
    modes = boundary_modes(spec, geom, mat, rows, ports)
    return spec, geom, rows, modes


@pytest.mark.parametrize("boundary", ["simply_supported", "clamped"])
def test_port_displacement_uses_static_correction(boundary):
    spec, geom, rows, modes = _case(boundary)
    component = build_component(spec, frozenset({"edge"}))
    points = np.asarray([[0.0, 0.0, 0.0]])
    clamped = boundary == "clamped"
    expected = settlement_value(modes.edges[0], clamped, spec.dims_m, points)
    for index, row in enumerate(rows):
        shape = plate_shape(spec.dims_m, clamped, points, row[0], row[1])
        expected += modes.correction[index, 0] * shape / math.sqrt(row[3])
    scale = math.sqrt(modes.mass[0, 0])
    assert component.port_maps["middle"][-1, 0] == pytest.approx(
        expected[0] / scale, rel=1.0e-12
    )
    assert not np.isclose(modes.correction[0, 0], modes.coupling[0, 0])


def test_boundary_gain_is_the_full_condensed_plate_field():
    spec, geom, rows, modes = _case()
    component = build_component(spec, frozenset({"edge"}))
    frequency = 900.0
    nodes, weights = np.polynomial.legendre.leggauss(80)
    x = nodes * spec.dims_m[0] / 2.0
    y = nodes * spec.dims_m[1] / 2.0
    xx, yy = np.meshgrid(x, y, indexing="ij")
    points = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size)))
    area = np.outer(weights * spec.dims_m[0] / 2.0,
                    weights * spec.dims_m[1] / 2.0).ravel()
    distance = np.sqrt(1.0 + points[:, 0] ** 2 + points[:, 1] ** 2)
    kernel = _kernel(((0.0, 1.0),), area, [distance], frequency)
    field = settlement_value(modes.edges[0], False, spec.dims_m, points)
    for index, row in enumerate(rows):
        shape = plate_shape(spec.dims_m, False, points, row[0], row[1])
        field += modes.correction[index, 0] * shape / math.sqrt(row[3])
    expected = (0.5 * RHO_AIR * frequency
                * np.dot(field / math.sqrt(modes.mass[0, 0]), kernel))
    actual = component.aperture.gain_at(frequency)[-1]
    assert actual == pytest.approx(expected, rel=2.0e-11)
    assert abs(actual) > 0.0
