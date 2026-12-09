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
from sensetwin.sensors.audio.pbr_engine.physics.graph import body_scene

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
def test_a_migrated_plate_keeps_the_legacy_bank(support, monkeypatch):
    """The scene supplies the modes; the body supplies drive and loss."""
    monkeypatch.setattr(body_scene, "MIGRATED", frozenset())
    legacy = _bank(support)
    monkeypatch.setattr(body_scene, "MIGRATED", frozenset({"flat_plate"}))
    migrated = _bank(support)
    np.testing.assert_array_equal(
        migrated.frequency_hz, legacy.frequency_hz)
    np.testing.assert_array_equal(migrated.mass_kg, legacy.mass_kg)
    np.testing.assert_array_equal(migrated.rt60_s, legacy.rt60_s)
    np.testing.assert_array_equal(
        migrated.per_event_pickup_gains, legacy.per_event_pickup_gains)
    np.testing.assert_array_equal(
        migrated.radiation_gain, legacy.radiation_gain)
    assert migrated.labels == legacy.labels


def test_the_scene_decides_which_plate_modes_exist(monkeypatch):
    real = body_scene.body_spec

    def capped(context):
        spec = real(context)
        element = replace(spec.elements[0], max_modes=3)
        return replace(spec, elements=(element,))

    monkeypatch.setattr(body_scene, "body_spec", capped)
    assert _bank("free").frequency_hz.size == 3


def test_a_migrated_plate_still_names_its_bending_surface(monkeypatch):
    monkeypatch.setattr(body_scene, "MIGRATED", frozenset({"flat_plate"}))
    bank = _bank("free")
    assert bank.plate_wavenumbers is not None
    assert bank.bending_modes.all()
