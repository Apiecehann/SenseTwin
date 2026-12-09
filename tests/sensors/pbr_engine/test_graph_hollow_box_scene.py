"""The hollow-box scene: sealed lid, cavity, panels and frame beams."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import (
    AIR_IMPEDANCE, PI,
)
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.bodies import (
    BodyGeometrySpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    compile_assembly,
    hollow_box_scene,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.plate import (
    _lid_modal_mass,
    _plate_scale,
    _sealed_lid_modes,
)
from sensetwin.sensors.audio.pbr_engine.render.rigid.pulse import (
    RigidPulseMixin,
)


def _event():
    return SimpleNamespace(
        time_s=0.005, energy_j=0.01, v_impact_m_s=1.0, tau_c_s=0.0003
    )


def _reference_lid_modes():
    mat = resolve_si_material("hardwood")
    dims = (0.30, 0.20, 0.15)
    thickness = 0.004
    mass = mat.density_kg_m3 * dims[0] * dims[1] * dims[2]
    geometry = BodyGeometrySpec(
        mat.name, "closed_hollow_box", mass, dims, thickness,
        "edge_clamped",
    )
    panel = _lid_modal_mass(mat, geometry)
    return mat, geometry, _sealed_lid_modes(mat, geometry, panel)[0]


def test_hollow_box_scene_builds_lid_cavity_panels_and_frame():
    spec = hollow_box_scene()
    assert spec.name == "closed_hollow_box"
    assert [element.id for element in spec.elements] == [
        "lid", "bottom", "left", "right", "front", "back",
        "cavity", "frame_x", "frame_y",
    ]
    assert [element.kind for element in spec.elements[-3:]] == [
        "air_volume", "beam", "beam",
    ]
    assert [junction.kind for junction in spec.junctions] == ["glue"]
    assert spec.contact_ports == ("lid.p0",)


def test_hollow_box_lid_and_cavity_match_the_ritz_reference():
    _, _, reference = _reference_lid_modes()
    bank = compile_assembly(hollow_box_scene()).bank
    for expected in reference:
        nearest = float(bank.frequency_hz[
            np.argmin(np.abs(bank.frequency_hz - expected))
        ])
        assert nearest == pytest.approx(expected, rel=1.0e-9)


def test_hollow_box_frame_matches_the_legacy_beam_formula():
    mat = resolve_si_material("hardwood")
    root = 4.730040744862704
    bank = compile_assembly(hollow_box_scene()).bank
    for span in (0.30, 0.20):
        expected = (_plate_scale(mat, 0.004) * (root / span) ** 2
                    / (2.0 * PI))
        nearest = float(bank.frequency_hz[
            np.argmin(np.abs(bank.frequency_hz - expected))
        ])
        assert nearest == pytest.approx(expected, rel=1.0e-9)


def test_hollow_box_contact_port_drives_the_lid():
    bank = compile_assembly(hollow_box_scene()).bank
    assert bank.per_event_pickup_gains.shape[0] == 1
    assert np.any(bank.per_event_pickup_gains != 0.0)


def test_hollow_box_scene_is_passive_and_radiates():
    bank = compile_assembly(hollow_box_scene()).bank
    gamma = np.log(1000.0) / bank.rt60_s
    damping = 2.0 * bank.mass_kg * gamma
    radiated = 4.0 * np.pi * bank.radiation_magnitude ** 2 / AIR_IMPEDANCE
    assert float(np.sum(radiated)) <= float(np.sum(damping))
    assert np.all(radiated <= damping)
    assert np.all(bank.rt60_s > 0.0)


def test_hollow_box_scene_renders_finite_pressure():
    mat = resolve_si_material("hardwood")
    bank = compile_assembly(hollow_box_scene()).bank
    audio = RigidPulseMixin._render_modal_impacts(
        bank, [_event()], 4800, 0.05, mat, mat
    )
    assert np.all(np.isfinite(audio))
    assert float(np.max(np.abs(audio))) > 0.0


def test_hollow_box_scene_rejects_walls_thicker_than_half_the_box():
    with pytest.raises(ValueError):
        hollow_box_scene(thickness_m=0.075)
