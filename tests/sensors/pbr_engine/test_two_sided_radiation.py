"""The second side of a thin face and the environment behind it.

The aperture is one operator, so a sided face is checked the same way as a
one-sided one: against an independent dense quadrature of both planes. The
environment limits are analytic: a blocked back doubles the front pressure
and a free back cancels a compact mode into a dipole that grows linearly
with the thickness.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import (
    C_AIR,
    PI,
    RHO_AIR,
)
from sensetwin.sensors.audio.pbr_engine.physics import faces
from sensetwin.sensors.audio.pbr_engine.physics.body.gains import (
    _far_field_m,
    _radiated_power,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.shapes import plate_shape
from sensetwin.sensors.audio.pbr_engine.physics.sided_kernel import (
    BLOCKED,
    CAVITY,
    FULL_WEIGHTS,
    UPPER_WEIGHTS,
    BackSide,
    power_spec,
    sides_for,
)


def _kernel(points, receiver, frequency):
    offset = (np.asarray(points, dtype=float)
              - np.asarray(receiver, dtype=float))
    distance = np.sqrt(np.sum(offset * offset, axis=1))
    k = 2.0 * PI * frequency / C_AIR
    return np.exp(-1j * k * (distance - 1.0)) / distance


def _two_sided_integral(points, cell, shape, receiver, frequency, mass, sides):
    total = np.zeros(len(points), dtype=complex)
    for z_m, weight in sides:
        plane = points.copy()
        plane[:, 2] += z_m
        total += weight * _kernel(plane, receiver, frequency)
    return (0.5 * RHO_AIR * frequency
            * np.sum(shape * total * cell) / math.sqrt(mass))


def _plate_points(dims, count):
    edge = (np.arange(count) + 0.5) / count
    uu, vv = np.meshgrid(edge, edge, indexing="ij")
    x = (uu - 0.5) * dims[0]
    y = (vv - 0.5) * dims[1]
    points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    return points, dims[0] * dims[1] / count ** 2


def test_a_face_without_a_back_keeps_one_side():
    assert sides_for(None) == ((0.0, 1.0),)
    assert power_spec(None) is None


def test_a_blocked_back_is_the_image_of_the_front():
    thickness = 0.012
    sides = sides_for(BackSide(thickness, BLOCKED))
    assert sides == ((0.0, 2.0), (-thickness, 0.0))
    face = faces.panel(
        (0.30, 0.20), (1, 1), back=faces.back_blocked(thickness))
    plain = faces.panel((0.30, 0.20), (1, 1))
    rows = [((1, 1), 300.0, 0.4)]
    blocked = faces.aperture(face, rows).gain_modal()[0]
    front = faces.aperture(plain, rows).gain_modal()[0]
    assert blocked == pytest.approx(2.0 * front, rel=1.0e-12)


def test_a_half_blocked_back_sits_between_the_two_limits():
    thickness = 0.012
    rows = [((1, 1), 300.0, 0.4)]
    gains = [
        faces.aperture(
            faces.panel((0.30, 0.20), (1, 1),
                        back=BackSide(thickness, BLOCKED, fraction)),
            rows,
        ).gain_modal()[0]
        for fraction in (0.0, 0.5, 1.0)
    ]
    assert abs(gains[0]) < abs(gains[1]) < abs(gains[2])
    assert gains[1] == pytest.approx(0.5 * (gains[0] + gains[2]), rel=1.0e-9)


def test_a_free_back_cancels_as_the_thickness():
    """The residual of two nearly coincident sides is linear in thickness."""
    rows = [((1, 1), 120.0, 0.4)]
    plain = faces.panel((0.35, 0.28), (1, 1), receiver=faces.TABLE_RECEIVER)
    front = faces.aperture(plain, rows).gain_modal()[0]
    residual = {}
    for thickness in (0.005, 0.010):
        face = faces.panel((0.35, 0.28), (1, 1),
                           receiver=faces.TABLE_RECEIVER,
                           back=faces.back_free(thickness))
        residual[thickness] = faces.aperture(face, rows).gain_modal()[0]
        assert abs(residual[thickness]) < 3.0e-2 * abs(front)
    ratio = abs(residual[0.010]) / abs(residual[0.005])
    assert ratio == pytest.approx(2.0, rel=2.0e-2)


def test_a_free_back_matches_a_dense_quadrature_of_both_planes():
    dims, hz, mass, thickness = (0.30, 0.20), 700.0, 0.5, 0.008
    face = faces.panel(dims, (2, 1), receiver=faces.TABLE_RECEIVER,
                       back=faces.back_free(thickness))
    got = faces.aperture(face, [((2, 1), hz, mass)]).gain_modal()[0]
    points, cell = _plate_points(dims, 400)
    shape = plate_shape(dims, False, points, 2, 1)
    want = _two_sided_integral(points, cell, shape, face.receiver, hz, mass,
                               sides_for(face.back))
    assert got == pytest.approx(want, rel=5.0e-3, abs=1.0e-14)


def test_a_cavity_back_keeps_the_outer_side():
    """An enclosed back is the one-sided value, not a silent face."""
    plain = faces.panel((0.2, 0.1), (1, 1))
    face = faces.panel((0.2, 0.1), (1, 1), back=BackSide(0.004, CAVITY))
    rows = [((1, 1), 500.0, 0.1)]
    got = faces.aperture(face, rows).gain_modal()[0]
    want = faces.aperture(plain, rows).gain_modal()[0]
    assert got == want
    assert sides_for(face.back) == ((0.0, 1.0),)
    assert power_spec(face.back) is None


def test_a_face_kind_without_a_back_cannot_carry_one():
    face = faces.disk_piston(0.05)
    sided = faces.Face("disk_piston", (0.05,),
                       back=faces.back_free(0.004))
    with pytest.raises(ValueError):
        faces.aperture(sided, [((), 500.0, 0.1)])
    assert face.back is None


def test_a_compact_blocked_panel_radiates_twice_its_front():
    plain = faces.panel((0.02, 0.02), (1, 1))
    sided = faces.panel((0.02, 0.02), (1, 1),
                        back=faces.back_blocked(0.004))
    rows = [((1, 1), 100.0, 1.0)]
    front = faces.aperture(plain, rows).gain_modal()[0]
    assert _radiated_power(plain, rows)[0] == pytest.approx(
        abs(front) ** 2, rel=2.0e-2)
    power = _radiated_power(sided, rows)[0]
    assert power == pytest.approx(2.0 * abs(front) ** 2, rel=2.0e-2)


def test_a_compact_free_panel_averages_to_a_third_of_its_axis():
    face = faces.panel((0.02, 0.02), (1, 1), back=faces.back_free(0.004))
    rows = [((1, 1), 100.0, 1.0)]
    distance = _far_field_m(face, rows)
    axis = faces.aperture(
        replace(face, receiver=(0.0, 0.0, distance)), rows
    ).gain_modal()[0]
    power = _radiated_power(face, rows)[0]
    assert power / abs(axis * distance) ** 2 == pytest.approx(
        1.0 / 3.0, rel=5.0e-2)


def test_the_radiated_power_is_read_in_the_far_field():
    """A free plate's one-metre pressure is its near field, not its power."""
    face = faces.panel((0.90, 0.60, 0.0125), (2, 2),
                       receiver=faces.TABLE_RECEIVER,
                       back=faces.back_free(0.0125))
    rows = [((2, 2), 156.7, 3.0)]
    directions, weights = power_spec(face.back)
    near = sum(
        weight * abs(faces.aperture(
            replace(face, receiver=direction), rows).gain_modal()[0]) ** 2
        for direction, weight in zip(directions, weights)
    )
    power = _radiated_power(face, rows)[0]
    assert power < 0.5 * near


def test_the_direction_weights_are_a_solid_angle_mean():
    assert sum(FULL_WEIGHTS) == pytest.approx(1.0, rel=1.0e-15)
    assert sum(UPPER_WEIGHTS) == pytest.approx(0.5, rel=1.0e-15)


def test_a_face_pose_sets_the_retarded_phase():
    """Two placements of one surface are half a metre apart, not coincident."""
    dims, rows = (0.20, 0.15, 0.004), [((1, 1), 400.0, 0.02)]
    up = faces.panel(dims, (1, 1), "supported", position=(0.0, 0.0, 0.3))
    down = faces.panel(dims, (1, 1), "supported", position=(0.0, 0.0, -0.3))
    assert up.posed and down.posed
    pair = [faces.aperture(face, rows).gain_modal()[0]
            for face in (up, down)]
    k = 2.0 * PI * 400.0 / C_AIR
    # Every surface point moves 0.6 m closer or further, so the relative
    # phase is k times that path, within the face's own extent.
    assert np.angle(pair[0] / pair[1]) == pytest.approx(
        np.angle(np.exp(1j * k * 0.6)), abs=2.0e-2)
    assert abs(pair[0]) != pytest.approx(abs(pair[1]))


def test_an_unposed_face_keeps_the_origin_microphone():
    face = faces.panel((0.20, 0.15, 0.004), (1, 1), "supported")
    assert not face.posed
    assert faces.aperture(face, [((1, 1), 400.0, 0.02)])._flat


def _faces_of(monkeypatch, material, geom):
    """Every panel face the body compiler builds, in order."""
    from sensetwin.sensors.audio.pbr_engine.physics.body import (
        body_modes,
        body_modes_shapes,
        compile_body_resonator,
    )

    seen = []

    def _spy(module):
        original = getattr(module, "panel", None)
        if original is None:
            return

        def spy(*args, **kwargs):
            face = original(*args, **kwargs)
            seen.append(face)
            return face

        monkeypatch.setattr(module, "panel", spy)

    _spy(body_modes)
    _spy(body_modes_shapes)
    compile_body_resonator(material, geom)
    return seen


def test_a_box_panel_states_the_cavity_behind_it():
    """The scene states the box's own cavity as the back of every panel."""
    from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
        resolve_si_material,
    )
    from sensetwin.sensors.audio.pbr_engine.physics.bodies import (
        BodyGeometrySpec,
    )
    from sensetwin.sensors.audio.pbr_engine.physics.graph import (
        compile_assembly,
    )
    from sensetwin.sensors.audio.pbr_engine.physics.graph import body_scene

    material = resolve_si_material("hardwood")
    geom = BodyGeometrySpec(material.name, "closed_hollow_box", 0.4,
                            (0.20, 0.15, 0.10), 0.006, "free")
    context = body_scene.BodyContext(
        geom=geom, mat=material, strike_radii=(.006,),
        points=body_scene.contact_points(geom, None))
    spec = body_scene.body_spec(context)
    assert all(element.environment == CAVITY for element in spec.elements)
    faces_built = compile_assembly(spec).mode_faces
    assert faces_built
    assert all(face.back is not None for face in faces_built)
    assert {face.back.environment for face in faces_built} == {CAVITY}


def test_a_resting_plate_states_no_environment(monkeypatch):
    """The scene has to say what holds a face up before it is assigned one."""
    from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
        resolve_si_material,
    )
    from sensetwin.sensors.audio.pbr_engine.physics.bodies import (
        BodyGeometrySpec,
    )

    material = resolve_si_material("hardwood")
    geom = BodyGeometrySpec(material.name, "flat_table", 12.0,
                            (0.80, 0.50, 0.030), 0.030, "table_resting")
    assert _faces_of(monkeypatch, material, geom)
    assert all(face.back is None for face in _faces_of(monkeypatch, material,
                                                       geom))
