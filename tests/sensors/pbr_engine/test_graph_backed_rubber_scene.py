"""Backed rubber: legacy bank and rendered-pressure parity."""
from __future__ import annotations

from types import SimpleNamespace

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
    backed_rubber_scene,
    compile_assembly,
)
from sensetwin.sensors.audio.pbr_engine.render.rigid.pulse import (
    RigidPulseMixin,
)


def _legacy(support: str = "table_resting"):
    mat = resolve_si_material("silicone")
    dims = (0.10, 0.10, 0.005)
    mass = mat.density_kg_m3 * dims[0] * dims[1] * dims[2]
    geom = BodyGeometrySpec(
        mat.name, "flat_plate", mass, dims, dims[2], support
    )
    load = BodyGeometrySpec(
        mat.name, "solid_sphere", 0.5, (0.02, 0.001, 0.001)
    )
    bank = compile_body_resonator(
        mat, geom, None, ((0.0, 0.0, 0.0),),
        contact_load=(load, mat),
    )
    return mat, bank


def _event():
    return SimpleNamespace(
        time_s=0.005, energy_j=0.01, v_impact_m_s=1.0, tau_c_s=0.0003
    )


@pytest.mark.parametrize("support", ["table_resting", "fixed_static"])
def test_backed_rubber_scene_matches_the_legacy_bank(support):
    _, legacy = _legacy(support)
    bank = compile_assembly(
        backed_rubber_scene(support=support)
    ).bank
    mass = legacy.mass_kg[0]
    assert bank.frequency_hz.size == 1
    np.testing.assert_allclose(
        bank.frequency_hz, legacy.frequency_hz, rtol=1.0e-12
    )
    np.testing.assert_allclose(
        bank.rt60_s, legacy.rt60_s, rtol=1.0e-12
    )
    np.testing.assert_allclose(
        bank.gain_rad * np.sqrt(mass), legacy.gain_rad, rtol=1.0e-12
    )
    np.testing.assert_allclose(
        bank.per_event_pickup_gains * np.sqrt(mass),
        legacy.per_event_pickup_gains, rtol=1.0e-12, atol=1.0e-15,
    )
    np.testing.assert_allclose(
        bank.loss_eta, legacy.loss_eta, rtol=1.0e-12
    )


@pytest.mark.parametrize("support", ["table_resting", "fixed_static"])
def test_backed_rubber_scene_render_matches_the_legacy_kernel(support):
    mat, legacy = _legacy(support)
    bank = compile_assembly(
        backed_rubber_scene(support=support)
    ).bank
    legacy_audio = RigidPulseMixin._render_modal_impacts(
        legacy, [_event()], 4800, 0.05, mat, mat
    )
    scene_audio = RigidPulseMixin._render_modal_impacts(
        bank, [_event()], 4800, 0.05, mat, mat
    )
    scale = max(float(np.max(np.abs(legacy_audio))), 1.0e-300)
    assert float(np.max(np.abs(scene_audio - legacy_audio))) <= 1.0e-9 * scale


def test_backed_rubber_scene_is_one_layer_node():
    spec = backed_rubber_scene()
    assert spec.name == "backed_rubber"
    assert len(spec.elements) == 1
    assert spec.elements[0].kind == "layer"
    assert spec.elements[0].layer_basis == "shear"
    assert spec.contact_ports == ("pad.p0",)


def test_backed_rubber_rejects_an_unsupported_support():
    with pytest.raises(ValueError):
        backed_rubber_scene(support="free")
