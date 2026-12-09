"""Loaded porous cushion: legacy bank and rendered-pressure parity."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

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
    compile_assembly,
    loaded_porous_scene,
)
from sensetwin.sensors.audio.pbr_engine.render.rigid.pulse import (
    RigidPulseMixin,
)


def _legacy():
    mat = resolve_si_material("open_cell_foam")
    load_mat = resolve_si_material("hardwood")
    dims = (0.20, 0.20, 0.02)
    mass = mat.density_kg_m3 * dims[0] * dims[1] * dims[2]
    geom = BodyGeometrySpec(
        mat.name, "porous_mat", mass, dims, dims[2], "table_resting"
    )
    load = BodyGeometrySpec(
        load_mat.name, "solid_sphere", 1.0, (0.05, 0.001, 0.001)
    )
    bank = compile_body_resonator(
        mat, geom, None, ((0.0, 0.0, 0.0),),
        contact_load=(load, load_mat),
    )
    return mat, bank


def _event():
    return SimpleNamespace(
        time_s=0.005, energy_j=0.01, v_impact_m_s=1.0, tau_c_s=0.0003
    )


def test_loaded_porous_scene_matches_the_legacy_bank():
    _, legacy = _legacy()
    bank = compile_assembly(loaded_porous_scene()).bank
    mass = legacy.mass_kg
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


def test_loaded_porous_scene_render_matches_the_legacy_kernel():
    mat, legacy = _legacy()
    bank = compile_assembly(loaded_porous_scene()).bank
    legacy_audio = RigidPulseMixin._render_modal_impacts(
        legacy, [_event()], 4800, 0.05, mat, mat
    )
    scene_audio = RigidPulseMixin._render_modal_impacts(
        bank, [_event()], 4800, 0.05, mat, mat
    )
    scale = max(float(np.max(np.abs(legacy_audio))), 1.0e-300)
    assert float(np.max(np.abs(scene_audio - legacy_audio))) <= 1.0e-9 * scale


def test_loaded_porous_scene_is_one_compression_layer():
    spec = loaded_porous_scene()
    assert spec.name == "loaded_porous"
    assert len(spec.elements) == 1
    assert spec.elements[0].kind == "layer"
    assert spec.elements[0].layer_basis == "compression"
    assert spec.contact_ports == ("pad.p0",)
