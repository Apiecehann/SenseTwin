"""Solid block and sphere scenes: bulk mode parity and drive ports."""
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
    AssemblySpec,
    AssemblySpecError,
    ElementSpec,
    PortSpec,
    compile_assembly,
    solid_block_scene,
    solid_sphere_scene,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.elements import (
    build_component,
)
from sensetwin.sensors.audio.pbr_engine.render.rigid.pulse import (
    RigidPulseMixin,
)

_BLOCK = (0.30, 0.20, 0.15)
_SPHERE = 0.08


def _event():
    return SimpleNamespace(
        time_s=0.005, energy_j=0.01, v_impact_m_s=1.0, tau_c_s=0.0003
    )


def _legacy_block(material="hardwood"):
    mat = resolve_si_material(material)
    mass = mat.density_kg_m3 * _BLOCK[0] * _BLOCK[1] * _BLOCK[2]
    geom = BodyGeometrySpec(
        mat.name, "solid_block", mass, _BLOCK, 0.0, "free"
    )
    return mat, compile_body_resonator(
        mat, geom, strike_points=[(0.0, 0.0, 0.0)]
    )


def _legacy_sphere(material="hardwood"):
    mat = resolve_si_material(material)
    mass = mat.density_kg_m3 * 4.0 * math.pi * _SPHERE ** 3 / 3.0
    geom = BodyGeometrySpec(
        mat.name, "solid_sphere", mass, (_SPHERE, _SPHERE, _SPHERE),
        0.0, "free",
    )
    return mat, compile_body_resonator(
        mat, geom, strike_points=[(0.0, 0.0, 0.0)]
    )


def test_solid_block_scene_builds_one_block():
    spec = solid_block_scene()
    assert spec.name == "solid_block"
    assert [element.kind for element in spec.elements] == ["solid"]
    element = spec.elements[0]
    assert element.solid_basis == "block"
    assert element.dims_m == _BLOCK
    assert spec.junctions == ()
    assert spec.contact_ports == ("block.p0",)


def test_solid_sphere_scene_builds_one_sphere():
    spec = solid_sphere_scene()
    element = spec.elements[0]
    assert element.solid_basis == "sphere"
    assert element.dims_m == (_SPHERE, _SPHERE, _SPHERE)
    assert spec.contact_ports == ("sphere.p0",)


def test_solid_block_scene_matches_the_legacy_block_frequencies():
    _, legacy = _legacy_block()
    bank = compile_assembly(solid_block_scene()).bank
    assert bank.frequency_hz.size == legacy.frequency_hz.size
    np.testing.assert_allclose(
        np.sort(bank.frequency_hz),
        np.sort(legacy.frequency_hz),
        rtol=1.0e-12,
    )


def test_solid_block_labels_keep_bend_axial_torsion_and_weyl():
    bank = compile_assembly(solid_block_scene()).bank
    labels = [label.split(":", 1)[1] for label in bank.labels]
    assert labels.count("bend") == 18
    assert labels.count("axial") == 3
    assert labels.count("torsion") == 3
    assert labels.count("weyl") == 18


def test_solid_sphere_scene_matches_the_spheroidal_formula():
    _, legacy = _legacy_sphere()
    bank = compile_assembly(solid_sphere_scene()).bank
    assert bank.frequency_hz.size == legacy.frequency_hz.size > 0
    np.testing.assert_allclose(
        np.sort(bank.frequency_hz),
        np.sort(legacy.frequency_hz),
        rtol=1.0e-12,
    )
    assert {label.split(":", 1)[1] for label in bank.labels} == {
        "spheroidal"
    }


def test_solid_scene_mass_matches_the_geometry():
    block = build_component(solid_block_scene().elements[0])
    sphere = build_component(solid_sphere_scene().elements[0])
    mat = resolve_si_material("hardwood")
    block_mass = mat.density_kg_m3 * _BLOCK[0] * _BLOCK[1] * _BLOCK[2]
    sphere_mass = mat.density_kg_m3 * 4.0 * math.pi * _SPHERE ** 3 / 3.0
    assert block.total_mass_kg == pytest.approx(block_mass)
    assert sphere.total_mass_kg == pytest.approx(sphere_mass)


def test_solid_scene_is_passive_and_radiates():
    for scene in (solid_block_scene(), solid_sphere_scene()):
        bank = compile_assembly(scene).bank
        gamma = np.log(1000.0) / bank.rt60_s
        damping = 2.0 * bank.mass_kg * gamma
        radiated = 4.0 * np.pi * bank.radiation_magnitude ** 2 / AIR_IMPEDANCE
        assert float(np.sum(radiated)) <= float(np.sum(damping))
        assert np.all(radiated <= damping)
        assert np.all(bank.rt60_s > 0.0)


def test_solid_scene_renders_finite_pressure():
    mat = resolve_si_material("hardwood")
    for scene in (solid_block_scene(), solid_sphere_scene()):
        bank = compile_assembly(scene).bank
        audio = RigidPulseMixin._render_modal_impacts(
            bank, [_event()], 4800, 0.05, mat, mat
        )
        assert np.all(np.isfinite(audio))
        assert float(np.max(np.abs(audio))) > 0.0


def test_solid_scene_honours_the_mode_cap():
    block = compile_assembly(solid_block_scene(max_modes=3)).bank
    sphere = compile_assembly(solid_sphere_scene(max_modes=2)).bank
    assert block.frequency_hz.size == 3
    assert sphere.frequency_hz.size == 2


def test_an_unknown_solid_basis_is_rejected():
    element = ElementSpec(
        "block", "solid", "hardwood", _BLOCK, solid_basis="pyramid"
    )
    with pytest.raises(AssemblySpecError):
        AssemblySpec((element,), ())


def test_a_solid_basis_is_limited_to_a_solid():
    element = ElementSpec(
        "plate", "plate", "hardwood", (0.3, 0.2, 0.004),
        thickness_m=0.004, solid_basis="sphere",
    )
    with pytest.raises(AssemblySpecError):
        AssemblySpec((element,), ())


def test_a_solid_rejects_a_volume_port():
    element = ElementSpec(
        "block", "solid", "hardwood", _BLOCK,
        ports=(PortSpec("volume", "volume"),),
    )
    with pytest.raises(AssemblySpecError):
        AssemblySpec((element,), ())


def test_solid_block_scene_rejects_non_positive_dimensions():
    with pytest.raises(ValueError):
        solid_block_scene(dims_m=(0.0, 0.2, 0.1))
