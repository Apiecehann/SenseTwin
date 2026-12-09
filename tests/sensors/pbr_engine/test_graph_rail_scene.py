"""The rail scene: a free plate on two distributed line bearings."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import AIR_IMPEDANCE
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    compile_assembly,
    rail_scene,
)
from sensetwin.sensors.audio.pbr_engine.render.rigid.pulse import (
    RigidPulseMixin,
)


def _event():
    return SimpleNamespace(
        time_s=0.005, energy_j=0.01, v_impact_m_s=1.0, tau_c_s=0.0003
    )


def test_rail_scene_builds_two_line_bearings():
    spec = rail_scene()
    assert spec.name == "rail_supported"
    assert [junction.kind for junction in spec.junctions] == [
        "line_support", "line_support",
    ]
    assert spec.contact_ports == ("plate.p0",)
    rail_ports = [
        port for port in spec.elements[0].ports if port.kind == "line"
    ]
    assert [port.id for port in rail_ports] == ["rail_left", "rail_right"]
    assert all(port.length_m == pytest.approx(0.30) for port in rail_ports)


def test_rail_support_raises_the_free_plate_frequencies():
    spec = rail_scene()
    free = compile_assembly(replace(spec, junctions=())).bank
    supported = compile_assembly(spec).bank
    assert supported.frequency_hz[0] > free.frequency_hz[0]


def test_rail_scene_is_passive_and_radiates():
    bank = compile_assembly(rail_scene()).bank
    gamma = np.log(1000.0) / bank.rt60_s
    damping = 2.0 * bank.mass_kg * gamma
    radiated = 4.0 * np.pi * bank.radiation_magnitude ** 2 / AIR_IMPEDANCE
    assert float(np.sum(radiated)) <= float(np.sum(damping))
    assert np.all(radiated <= damping)
    assert np.all(bank.rt60_s > 0.0)


def test_rail_scene_renders_finite_pressure():
    mat = resolve_si_material("hardwood")
    bank = compile_assembly(rail_scene()).bank
    audio = RigidPulseMixin._render_modal_impacts(
        bank, [_event()], 4800, 0.05, mat, mat
    )
    assert np.all(np.isfinite(audio))
    assert float(np.max(np.abs(audio))) > 0.0


def test_rail_scene_rejects_an_invalid_bearing():
    with pytest.raises(ValueError):
        rail_scene(rail_radius_m=0.0)
    with pytest.raises(ValueError):
        rail_scene(line_damping_ns_m2=-1.0)
