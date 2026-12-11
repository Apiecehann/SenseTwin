"""The migrated plate family takes its modes from the scene template."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.shapes import SUPPORT_BOUNDARIES
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.bodies import BodyGeometrySpec
from sensetwin.sensors.audio.pbr_engine.physics.body import (
    compile_body_resonator,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    ModalInertia,
    body_scene,
    compile_assembly,
)

_A, _B, _T = 0.4, 0.2, 0.002
_POINTS = ((0.0, 0.0, 0.0), (0.1, 0.05, 0.0))
_CLAMPED = {"fixed_static", "edge_clamped"}


def _bank(support: str, material: str = "steel"):
    mat = resolve_si_material(material)
    mass = mat.density_kg_m3 * _A * _B * _T
    geom = BodyGeometrySpec(
        mat.name, "flat_plate", mass, (_A, _B, _T), _T, support)
    return compile_body_resonator(
        mat, geom, strike_points=list(_POINTS),
        resolved_contact=support in _CLAMPED,
    )


@pytest.mark.parametrize("support", sorted(SUPPORT_BOUNDARIES))
def test_a_plate_body_takes_its_bank_from_the_scene(support):
    """The scene supplies the modes; the body supplies drive and loss."""
    bank = _bank(support)
    mat = resolve_si_material("steel")
    mass = mat.density_kg_m3 * _A * _B * _T
    geom = BodyGeometrySpec(
        mat.name, "flat_plate", mass, (_A, _B, _T), _T, support)
    context = body_scene.BodyContext(
        geom=geom, mat=mat, points=_POINTS,
        resolved_contact=support in _CLAMPED,
    )
    compiled = compile_assembly(body_scene.body_spec(context))
    scene = compiled.bank
    assert all(isinstance(record, ModalInertia)
               for record in compiled.mode_inertia)
    assert all(record.coordinate == "length" and record.unit == "kg"
               for record in compiled.mode_inertia)
    masses = np.asarray([record.value for record in compiled.mode_inertia])
    np.testing.assert_array_equal(bank.frequency_hz, scene.frequency_hz)
    np.testing.assert_allclose(bank.mass_kg, masses)
    if support == "nested_in_vessel":
        assert np.all(bank.rt60_s <= 0.26)
    else:
        np.testing.assert_allclose(bank.rt60_s, scene.rt60_s, rtol=1.0e-14)
    np.testing.assert_allclose(
        np.abs(bank.radiation_gain)/np.sqrt(masses),
        np.abs(scene.radiation_gain), rtol=1.0e-14, atol=1.0e-14)
    assert bank.labels == tuple("plate" for _ in scene.labels)


def test_the_scene_decides_which_plate_modes_exist(monkeypatch):
    real = body_scene.body_spec

    def capped(context):
        spec = real(context)
        element = replace(spec.elements[0], max_modes=3)
        return replace(spec, elements=(element,))

    monkeypatch.setattr(body_scene, "body_spec", capped)
    assert _bank("free").frequency_hz.size == 3


def test_a_plate_body_still_names_its_bending_surface():
    bank = _bank("free")
    assert bank.plate_wavenumbers is not None
    assert bank.bending_modes.all()
