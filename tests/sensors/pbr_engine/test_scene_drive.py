"""A scene's assembled bank states the same point drive as its body family.

The body resonator is the source of truth: a scene template must reproduce
its per-mode pressure ``pickup * gain / mass`` for every mode and every
strike port. The comparison below is exact to floating point, so a scene
that drifts from the family's own expression fails here rather than in a
canary.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.bodies import (
    BodyGeometrySpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.body import (
    compile_body_resonator,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    AssemblySpecError,
    ElementSpec,
    body_scene,
    compile_assembly,
    flat_plate_scene,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.drive_profile import (
    DriveProfile,
)

_TOLERANCE = 1.0e-12


def _mass(mat, volume: float) -> float:
    return mat.density_kg_m3 * volume


def _pairs(mat, geom, points, load=None, resolved=True):
    """The body bank and the scene bank of one body description."""
    body = compile_body_resonator(
        mat, geom, strike_points=points, contact_load=load,
        resolved_contact=resolved,
    )
    context = body_scene.BodyContext(
        geom=geom, mat=mat,
        points=body_scene.contact_points(geom, points),
        contact_load=load, resolved_contact=resolved,
    )
    scene = compile_assembly(body_scene.body_spec(context)).bank
    return body, scene


def _pressures(body, scene) -> tuple[np.ndarray, np.ndarray]:
    """Pressure per mode and per strike port, in each bank's own units."""
    assert body.frequency_hz.size == scene.frequency_hz.size
    np.testing.assert_allclose(
        body.frequency_hz, scene.frequency_hz, rtol=1.0e-12)
    body_p = (body.per_event_pickup_gains * body.radiation_gain[None, :]
              / body.mass_kg[None, :])
    scene_p = (scene.per_event_pickup_gains
               * scene.radiation_gain[None, :] / scene.mass_kg[None, :])
    return body_p, scene_p


def _assert_same_pressure(body, scene) -> None:
    body_p, scene_p = _pressures(body, scene)
    np.testing.assert_allclose(
        scene_p, body_p, rtol=_TOLERANCE, atol=0.0)


def _geom(mat, shape, dims, boundary="free", thickness=0.0):
    if shape == "solid_sphere":
        volume = 4.0 * math.pi * dims[0] ** 3 / 3.0
    elif shape == "thin_bowl_shell":
        cap_radius = (dims[0] ** 2 + dims[1] ** 2) / (2.0 * dims[1])
        volume = 2.0 * math.pi * cap_radius * dims[1] * dims[2]
    else:
        volume = math.prod(dims)
    return BodyGeometrySpec(
        mat.name, shape, _mass(mat, volume), dims, thickness, boundary)


@pytest.mark.parametrize(("material", "dims"), [
    ("hardwood", (0.1236, 0.0618, 0.0309)),
    ("steel", (0.09, 0.07, 0.05)),
    ("hardwood", (0.30, 0.20, 0.15)),
])
def test_a_block_scene_reproduces_the_body_drive(material, dims):
    mat = resolve_si_material(material)
    geom = _geom(mat, "solid_block", dims)
    body, scene = _pairs(mat, geom, [(0.0, 0.0, 0.0)])
    _assert_same_pressure(body, scene)


def test_every_strike_port_carries_the_family_drive():
    mat = resolve_si_material("hardwood")
    geom = _geom(mat, "solid_block", (0.20, 0.14, 0.08))
    points = [(0.0, 0.0, 0.0), (0.06, 0.03, 0.0)]
    body, scene = _pairs(mat, geom, points)
    assert len(scene.per_event_pickup_gains) == len(points)
    _assert_same_pressure(body, scene)


def test_a_sphere_scene_reproduces_the_body_drive():
    mat = resolve_si_material("hardwood")
    geom = _geom(mat, "solid_sphere", (0.08, 0.08, 0.08))
    body, scene = _pairs(mat, geom, [(0.02, 0.01, 0.01)])
    assert scene.frequency_hz.size > 1
    _assert_same_pressure(body, scene)


@pytest.mark.parametrize("loaded", [False, True])
def test_a_bowl_scene_reproduces_the_body_drive(loaded):
    mat = resolve_si_material("ceramic")
    geom = _geom(mat, "thin_bowl_shell", (0.08, 0.04, 0.004), thickness=0.004)
    load = None
    if loaded:
        striker = _geom(resolve_si_material("stainless_steel"),
                        "solid_sphere", (0.05, 0.05, 0.05))
        load = (striker, resolve_si_material("stainless_steel"))
    body, scene = _pairs(mat, geom, [(0.08, 0.0, 0.04)], load=load)
    _assert_same_pressure(body, scene)


def test_a_wall_drive_lands_on_the_wall_port_only():
    """The cap's own shape decides which points a family drives."""
    mat = resolve_si_material("ceramic")
    geom = _geom(mat, "thin_bowl_shell", (0.08, 0.04, 0.004), thickness=0.004)
    body, scene = _pairs(mat, geom, [(0.08, 0.0, 0.04)])
    _assert_same_pressure(body, scene)
    np.testing.assert_array_equal(
        scene.per_event_pickup_gains[0] != 0.0,
        body.per_event_pickup_gains[0] != 0.0,
    )
    assert np.any(scene.per_event_pickup_gains[0] != 0.0)


def test_the_box_and_plate_scenes_keep_their_drive():
    """The guard families already stated the body convention."""
    hardwood = resolve_si_material("hardwood")
    plate = _geom(hardwood, "flat_plate", (0.4, 0.3, 0.005), thickness=0.005)
    body, scene = _pairs(hardwood, plate, [(0.03, 0.02, 0.0)])
    _assert_same_pressure(body, scene)
    assert flat_plate_scene().elements[0].drive is None


def test_the_box_scene_keeps_its_whole_bank_drive():
    """A whole-bank family takes the scene outright, so it must not move."""
    mat = resolve_si_material("thin_wood_shell")
    geom = _geom(mat, "closed_hollow_box", (0.18, 0.14, 0.10),
                 boundary="edge_clamped", thickness=0.004)
    body, scene = _pairs(mat, geom, [(0.0, 0.0, 0.0)])
    _assert_same_pressure(body, scene)
    assert all(element.drive is None for element in
               body_scene.body_spec(body_scene.BodyContext(
                   geom=geom, mat=mat,
                   points=body_scene.contact_points(geom, None),
               )).elements)


def test_a_drive_belongs_to_the_families_that_read_it():
    profile = DriveProfile(local_mass_kg=1.0)
    element = ElementSpec(
        "plate", "plate", "hardwood", (0.3, 0.2, 0.004),
        thickness_m=0.004, ports=(), drive=profile,
    )
    with pytest.raises(AssemblySpecError):
        AssemblySpec((element,), ())


def test_a_drive_rule_must_be_one_the_calibration_knows():
    with pytest.raises(ValueError):
        DriveProfile(local_mass_kg=1.0, weight_rule="fitted")
    with pytest.raises(ValueError):
        DriveProfile(local_mass_kg=0.0)
