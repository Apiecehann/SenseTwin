"""The open vessel scene: shell wall, circular floor and air column."""
from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import (
    AIR_IMPEDANCE, C_AIR,
)
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    AssemblySpecError,
    ElementSpec,
    PortSpec,
    compile_assembly,
    vessel_scene,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.elements import (
    build_component,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.reduce import (
    solve_modes,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.plate import (
    _plate_scale,
)
from sensetwin.sensors.audio.pbr_engine.render.rigid.pulse import (
    RigidPulseMixin,
)


def _event():
    return SimpleNamespace(
        time_s=0.005, energy_j=0.01, v_impact_m_s=1.0, tau_c_s=0.0003
    )


def test_vessel_scene_builds_wall_floor_and_air():
    spec = vessel_scene()
    assert spec.name == "open_vessel"
    assert [element.kind for element in spec.elements] == [
        "shell", "plate", "air_column", "beam",
    ]
    assert [junction.kind for junction in spec.junctions] == [
        "glue", "glue", "spring",
    ]
    assert spec.contact_ports == ("floor.p0",)


def test_vessel_scene_floor_mode_matches_the_circular_plate():
    mat = resolve_si_material("hardwood")
    radius, thickness = 0.08, 0.003
    expected = (4.98 * _plate_scale(mat, thickness)
                / (2.0 * math.pi * radius * radius))
    floor = vessel_scene().elements[1]
    component = build_component(floor)
    modes = solve_modes(component.M, component.K, np.eye(2))
    nearest = float(modes.frequency_hz[
        np.argmin(np.abs(modes.frequency_hz - expected))
    ])
    assert nearest == pytest.approx(expected, rel=1.0e-12)


def test_vessel_scene_clamped_floor_uses_the_clamped_eigenvalue():
    mat = resolve_si_material("hardwood")
    radius, thickness = 0.08, 0.003
    expected = (10.22 * _plate_scale(mat, thickness)
                / (2.0 * math.pi * radius * radius))
    floor = vessel_scene(floor_boundary="clamped").elements[1]
    modes = solve_modes(
        build_component(floor).M, build_component(floor).K, np.eye(2)
    )
    nearest = float(modes.frequency_hz[
        np.argmin(np.abs(modes.frequency_hz - expected))
    ])
    assert nearest == pytest.approx(expected, rel=1.0e-12)


def test_vessel_scene_rejects_an_unsupported_floor_boundary():
    with pytest.raises(ValueError):
        compile_assembly(vessel_scene(floor_boundary="free"))


def test_a_planform_is_limited_to_a_plate():
    shell = ElementSpec(
        "wall", "shell", "hardwood", (0.08, 0.12, 0.003),
        boundary="free", thickness_m=0.003, planform="circular",
    )
    with pytest.raises(AssemblySpecError):
        AssemblySpec((shell,), ())


def test_vessel_scene_air_glue_removes_one_cavity_coordinate():
    base = vessel_scene()
    open_air = replace(base, junctions=(base.junctions[0],))
    sealed = compile_assembly(base).bank
    open_bank = compile_assembly(open_air).bank
    assert sealed.frequency_hz.size == open_bank.frequency_hz.size - 1
    assert np.all(np.isfinite(sealed.frequency_hz))
    assert np.all(sealed.frequency_hz > 0.0)


def test_vessel_scene_air_column_is_one_positive_mode():
    air = vessel_scene().elements[2]
    component = build_component(air)
    modes = solve_modes(component.M, component.K, np.eye(1))
    assert modes.frequency_hz.size == 1
    assert np.all(modes.frequency_hz > 0.0)
    assert np.all(np.isfinite(modes.frequency_hz))


def test_vessel_scene_air_column_frequency_uses_the_open_end():
    height, radius = 0.12, 0.08
    expected = C_AIR / (4.0 * (height + 0.61 * radius))
    air = vessel_scene().elements[2]
    component = build_component(air)
    assert math.sqrt(component.K[0, 0]) / (2.0 * math.pi) == pytest.approx(
        expected, rel=1.0e-12
    )


def test_vessel_scene_wall_junction_frequency_is_a_quarter_wave():
    mat = resolve_si_material("hardwood")
    expected = mat.wave_speed_m_s / (4.0 * 0.12)
    bank = compile_assembly(vessel_scene()).bank
    nearest = float(bank.frequency_hz[
        np.argmin(np.abs(bank.frequency_hz - expected))
    ])
    assert nearest == pytest.approx(expected, rel=5.0e-2)


def test_air_volume_depends_only_on_area_and_height():
    area, height = 0.02, 0.15
    square = ElementSpec(
        "air", "air_volume", "air",
        (math.sqrt(area), math.sqrt(area), height),
        ports=(PortSpec("volume", "volume"),), max_modes=2,
    )
    wide = ElementSpec(
        "air", "air_volume", "air", (0.10, area / 0.10, height),
        ports=(PortSpec("volume", "volume"),), max_modes=2,
    )
    a = build_component(square)
    b = build_component(wide)
    np.testing.assert_allclose(a.M, b.M, rtol=1.0e-12)
    np.testing.assert_allclose(a.K, b.K, rtol=1.0e-12)
    np.testing.assert_allclose(
        a.port_maps["volume"], b.port_maps["volume"], rtol=1.0e-12
    )


def test_vessel_structural_scale_precedes_mount_loss():
    plain = vessel_scene().elements[1]
    mounted = replace(plain, parallel_damping_ns_m=80.0)
    scaled = replace(plain, structural_damping_scale=6.0)
    both = replace(mounted, structural_damping_scale=6.0)
    base = build_component(plain)
    load = build_component(mounted)
    six = build_component(scaled)
    combined = build_component(both)
    np.testing.assert_allclose(six.damping_eta, 6.0*base.damping_eta)
    np.testing.assert_allclose(load.damping_eta - base.damping_eta,
                               combined.damping_eta - six.damping_eta)


@pytest.mark.parametrize("scale", [0.0, -1.0, float("nan")])
def test_vessel_rejects_an_invalid_structural_scale(scale):
    with pytest.raises(AssemblySpecError):
        vessel_scene(structural_damping_scale=scale)


def test_vessel_scene_is_passive_and_radiates():
    bank = compile_assembly(vessel_scene()).bank
    gamma = np.log(1000.0) / bank.rt60_s
    damping = 2.0 * bank.mass_kg * gamma
    radiated = 4.0 * np.pi * bank.radiation_magnitude ** 2 / AIR_IMPEDANCE
    assert float(np.sum(radiated)) <= float(np.sum(damping))
    # H3 dissipates the coherent far-field mean, not one receiver's power.
    # A directional mode may receive more strongly than it dissipates, so
    # only the total radiated-power budget is a per-scene passivity bound.
    assert np.all(bank.rt60_s > 0.0)


def test_vessel_scene_renders_finite_pressure():
    mat = resolve_si_material("hardwood")
    bank = compile_assembly(vessel_scene()).bank
    audio = RigidPulseMixin._render_modal_impacts(
        bank, [_event()], 4800, 0.05, mat, mat
    )
    assert np.all(np.isfinite(audio))
    assert float(np.max(np.abs(audio))) > 0.0


def test_vessel_scene_port_mobility_is_reciprocal():
    spec = vessel_scene(points=((0.0, 0.0, 0.0), (0.03, 0.02, 0.0)))
    bank = compile_assembly(spec).bank
    omega = 2.0 * np.pi * 600.0
    omega_k = 2.0 * np.pi * bank.frequency_hz
    denominator = (omega_k ** 2 - omega ** 2
                   + 1j * bank.loss_eta * omega_k * omega)
    mobility = (bank.per_event_pickup_gains
                * (1.0 / denominator)) @ bank.per_event_pickup_gains.T
    scale = max(abs(mobility[0, 1]), abs(mobility[1, 0]))
    assert abs(mobility[0, 1] - mobility[1, 0]) <= 1.0e-9 * max(
        scale, 1.0
    )


@pytest.mark.parametrize("name", ["radius_m", "height_m", "thickness_m"])
def test_vessel_scene_rejects_non_positive_dimensions(name):
    with pytest.raises(ValueError):
        vessel_scene(**{name: 0.0})


_ALUMINUM_VESSEL = (0.036, 0.12, 0.0005)


def _free_ring_frequencies():
    """The free-shell ring family of the aluminum vessel canary."""
    mat = resolve_si_material("aluminum")
    radius, _, thickness = _ALUMINUM_VESSEL
    scale = _plate_scale(mat, thickness) / (2.0 * math.pi * radius * radius)
    n = np.arange(2, 7)
    return scale * n * (n * n - 1.0) / np.sqrt(n * n + 1.0)


def test_the_floor_joint_does_not_pin_the_wall_ring():
    """The floor is joined to the wall, it does not nail the wall down."""
    radius, height, thickness = _ALUMINUM_VESSEL
    bank = compile_assembly(vessel_scene(
        material="aluminum", radius_m=radius, height_m=height,
        thickness_m=thickness)).bank
    ring = [hz for label, hz in zip(bank.labels, bank.frequency_hz)
            if label == "wall:shell"]
    assert len(ring) == 5
    assert min(ring) == pytest.approx(
        float(_free_ring_frequencies()[0]), rel=5.0e-2)
