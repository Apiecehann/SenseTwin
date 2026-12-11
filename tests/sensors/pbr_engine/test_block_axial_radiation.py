"""Independent physical-axis checks for a wood block's axial radiation."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR, RHO_AIR
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics import faces
from sensetwin.sensors.audio.pbr_engine.physics.bodies import (
    BodyGeometrySpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.body import (
    compile_body_resonator,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    compile_assembly,
    solid_block_scene,
)

_DIMS = (0.11, 0.13, 0.105)
_ROWS = [((), 300.0, 0.4)]


def _normal(axis):
    return np.eye(3)[axis]


def _pair_quadrature(width, height, separation, axis, receiver, frequency,
                     mass=1.0, count=100):
    """Dense midpoint Rayleigh integral on independently placed end faces."""
    edge = (np.arange(count) + 0.5) / count
    xx, yy = np.meshgrid(
        (edge - 0.5) * width, (edge - 0.5) * height, indexing="ij",
    )
    transverse = [value for value in range(3) if value != axis]
    points = np.zeros((2, count, count, 3))
    for half, offset in enumerate((-separation / 2, separation / 2)):
        points[half, :, :, axis] = offset
        points[half, :, :, transverse[0]] = xx
        points[half, :, :, transverse[1]] = yy
    points = points.reshape(-1, 3)
    offset = points - np.asarray(receiver)
    distance = np.sqrt(np.sum(offset * offset, axis=1))
    k = 2.0 * np.pi * frequency / C_AIR
    kernel = np.exp(-1j * k * (distance - 1.0)) / distance
    cell = width * height / count ** 2
    return (0.5 * RHO_AIR * frequency * np.sum(kernel) * cell
            / np.sqrt(mass))


@pytest.mark.parametrize("axis", [-1, 3, 1.5])
def test_piston_pair_rejects_an_unknown_physical_axis(axis):
    with pytest.raises(ValueError, match="axis"):
        faces.piston_pair(_DIMS[:2], _DIMS[2], axis=axis)


def test_piston_pair_does_not_silently_ignore_a_translated_pose():
    face = faces.piston_pair(_DIMS[:2], _DIMS[2], axis=0)
    with pytest.raises(ValueError, match="states no pose"):
        faces.aperture(replace(face, position=(1.0, 0.0, 0.0)), _ROWS)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_piston_pair_geometry_and_normal_follow_the_physical_axis(axis):
    face = faces.piston_pair(_DIMS[:2], _DIMS[2], axis=axis)
    aperture = faces.aperture(face, _ROWS)
    normal = _normal(axis)
    assert face.axis == axis
    np.testing.assert_allclose(face.normal, normal)
    np.testing.assert_allclose(face.receiver, normal)
    np.testing.assert_allclose(
        np.unique(aperture.points[:, axis]),
        [-_DIMS[2] / 2.0, _DIMS[2] / 2.0],
    )
    transverse = [value for value in range(3) if value != axis]
    for coordinate, span in zip(transverse, _DIMS[:2]):
        values = aperture.points[:, coordinate]
        assert values.min() > -span / 2.0
        assert values.max() < span / 2.0
        assert np.ptp(values) == pytest.approx(span * 23.0 / 24.0)
    assert aperture.weights.sum() == pytest.approx(
        2.0 * _DIMS[0] * _DIMS[1],
    )


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_piston_pair_gain_matches_an_independent_physical_quadrature(axis):
    face = faces.piston_pair(_DIMS[:2], _DIMS[2], axis=axis)
    receiver = (0.4, -0.3, 0.7)
    redirected = faces.aperture(replace(face, receiver=receiver), _ROWS)
    got = redirected.gain_modal()[0]
    want = _pair_quadrature(
        *_DIMS, axis, receiver, 300.0, mass=0.4,
    )
    assert got == pytest.approx(want, rel=5.0e-3, abs=1.0e-14)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_piston_pair_directivity_is_normal_to_its_end_faces(axis):
    dims = (0.04, 0.03, 0.05)
    face = faces.piston_pair(dims[:2], dims[2], axis=axis)
    frequency = C_AIR / (2.0 * dims[2])
    rows = [((), frequency, 1.0)]
    normal = _normal(axis)
    broadside = _normal((axis + 1) % 3)
    on_axis = faces.aperture(
        replace(face, receiver=tuple(4.0 * normal)), rows,
    ).gain_modal()[0]
    off_axis = faces.aperture(
        replace(face, receiver=tuple(4.0 * broadside)), rows,
    ).gain_modal()[0]
    assert abs(off_axis) > 4.0 * abs(on_axis)


def _axial_mode(labels, frequencies, axis, material):
    wanted = material.wave_speed_m_s / (2.0 * _DIMS[axis])
    rows = zip(labels, frequencies)
    return next(
        index for index, (label, frequency) in enumerate(rows)
        if label.rsplit(":", 1)[-1] == "axial"
        and np.isclose(frequency, wanted, rtol=1.0e-10)
    )


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_body_axial_gain_uses_the_grain_axis_surface(axis):
    material = resolve_si_material("hardwood")
    geometry = BodyGeometrySpec(
        material.name, "solid_block", np.prod(_DIMS) * material.density_kg_m3,
        _DIMS, grain_axis=axis,
    )
    bank = compile_body_resonator(material, geometry)
    index = _axial_mode(bank.labels, bank.frequency_hz, axis, material)
    mass = float(bank.mass_kg[index])
    frequency = float(bank.frequency_hz[index])
    transverse = [value for value in range(3) if value != axis]
    spans = tuple(_DIMS[value] for value in transverse) + (_DIMS[axis],)
    want = _pair_quadrature(
        *spans, axis, _normal(axis), frequency, mass=mass, count=160,
    ) * np.sqrt(mass)
    assert bank.radiation_gain[index] == pytest.approx(
        want, rel=3.0e-2, abs=1.0e-12,
    )


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_graph_axial_face_states_the_grain_axis_normal_and_gain(axis):
    material = resolve_si_material("hardwood")
    compiled = compile_assembly(
        solid_block_scene(material, _DIMS, grain_axis=axis),
    )
    bank = compiled.bank
    index = _axial_mode(bank.labels, bank.frequency_hz, axis, material)
    face = compiled.mode_faces[index]
    normal = _normal(axis)
    assert face.kind == "piston_pair"
    assert face.axis == axis
    np.testing.assert_allclose(face.normal, normal)
    np.testing.assert_allclose(face.receiver, normal)
    transverse = [value for value in range(3) if value != axis]
    assert face.dims == (
        _DIMS[transverse[0]], _DIMS[transverse[1]], _DIMS[axis],
    )
    mass = compiled.mode_inertia[index].value
    want = _pair_quadrature(
        *face.dims, axis, normal, float(bank.frequency_hz[index]), mass=mass,
        count=160,
    )
    assert bank.radiation_gain[index] == pytest.approx(
        want, rel=3.0e-2, abs=1.0e-12,
    )
