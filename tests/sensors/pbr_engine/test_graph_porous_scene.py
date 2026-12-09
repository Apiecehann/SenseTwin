"""Porous pad scene: legacy bank and rendered-pressure parity."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import AIR_IMPEDANCE
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.bodies import BodyGeometrySpec
from sensetwin.sensors.audio.pbr_engine.physics.body import (
    compile_body_resonator,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    compile_assembly,
    porous_pad_scene,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.elements import (
    build_component,
)
from sensetwin.sensors.audio.pbr_engine.render.rigid.pulse import (
    RigidPulseMixin,
)

_PAD = (0.20, 0.20, 0.02)


def _event():
    return SimpleNamespace(
        time_s=0.005, energy_j=0.01, v_impact_m_s=1.0, tau_c_s=0.0003
    )


def _legacy_pad(material="open_cell_foam"):
    mat = resolve_si_material(material)
    length, width, thickness = _PAD
    mass = mat.density_kg_m3 * length * width * thickness
    geom = BodyGeometrySpec(
        mat.name, "porous_mat", mass, _PAD, 0.0, "table_resting"
    )
    return mat, compile_body_resonator(
        mat, geom, strike_points=[(0.0, 0.0, 0.0)]
    )


def _aligned(bank, legacy):
    graph = np.argsort(bank.frequency_hz)
    old = np.argsort(legacy.frequency_hz)
    return graph, old


def test_porous_pad_scene_builds_one_pad():
    spec = porous_pad_scene()
    assert spec.name == "porous_pad"
    assert [element.kind for element in spec.elements] == ["porous"]
    assert spec.elements[0].boundary == "rigid"
    assert spec.contact_ports == ("pad.p0",)


def test_porous_pad_scene_matches_the_legacy_bank():
    _, legacy = _legacy_pad()
    bank = compile_assembly(porous_pad_scene()).bank
    graph, old = _aligned(bank, legacy)
    mass = legacy.mass_kg[old]
    assert bank.frequency_hz.size == legacy.frequency_hz.size == 4
    np.testing.assert_allclose(
        bank.frequency_hz[graph], legacy.frequency_hz[old], rtol=1.0e-12
    )
    np.testing.assert_allclose(
        bank.rt60_s[graph], legacy.rt60_s[old], rtol=1.0e-12
    )
    np.testing.assert_allclose(
        bank.gain_rad[graph] * np.sqrt(mass),
        legacy.gain_rad[old], rtol=1.0e-12,
    )
    np.testing.assert_allclose(
        bank.per_event_pickup_gains[0][graph] * np.sqrt(mass),
        legacy.per_event_pickup_gains[0][old], rtol=1.0e-12,
        atol=1.0e-15,
    )
    np.testing.assert_allclose(
        bank.loss_eta[graph], legacy.loss_eta[old], rtol=1.0e-12
    )


def test_porous_pad_scene_render_matches_the_legacy_kernel():
    mat, legacy = _legacy_pad()
    bank = compile_assembly(porous_pad_scene()).bank
    old_audio = RigidPulseMixin._render_modal_impacts(
        legacy, [_event()], 4800, 0.05, mat, mat
    )
    new_audio = RigidPulseMixin._render_modal_impacts(
        bank, [_event()], 4800, 0.05, mat, mat
    )
    scale = max(float(np.max(np.abs(old_audio))), 1.0e-300)
    assert float(np.max(np.abs(new_audio - old_audio))) <= 1.0e-9 * scale
    assert float(np.max(np.abs(old_audio))) > 0.0


def test_porous_pad_scene_labels_are_compression_modes():
    bank = compile_assembly(porous_pad_scene()).bank
    labels = [label.split(":", 1)[1] for label in bank.labels]
    assert labels == ["compression"] * 4


def test_porous_pad_scene_is_passive_and_radiates():
    bank = compile_assembly(porous_pad_scene()).bank
    gamma = np.log(1000.0) / bank.rt60_s
    damping = 2.0 * bank.mass_kg * gamma
    radiated = 4.0 * np.pi * bank.radiation_magnitude ** 2 / AIR_IMPEDANCE
    assert float(np.sum(radiated)) <= float(np.sum(damping))
    assert np.all(radiated <= damping)
    assert np.all(bank.rt60_s > 0.0)


def test_porous_pad_scene_mass_matches_the_layer():
    mat = resolve_si_material("open_cell_foam")
    component = build_component(porous_pad_scene().elements[0])
    length, width, thickness = _PAD
    expected = mat.density_kg_m3 * length * width * thickness
    assert component.total_mass_kg == pytest.approx(expected)


def test_porous_pad_scene_honours_the_mode_cap():
    bank = compile_assembly(porous_pad_scene(max_modes=2)).bank
    assert bank.frequency_hz.size == 2


def test_porous_pad_rejects_a_non_fibrous_material():
    with pytest.raises(ValueError):
        compile_assembly(porous_pad_scene(material="hardwood"))


@pytest.mark.parametrize("dims", [
    (0.0, 0.2, 0.02),
    (0.2, 0.0, 0.02),
    (0.2, 0.2, 0.0),
])
def test_porous_pad_scene_rejects_non_positive_dimensions(dims):
    with pytest.raises(ValueError):
        porous_pad_scene(dims_m=dims)
