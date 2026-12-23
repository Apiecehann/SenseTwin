"""Wall scene: clamped-free Mindlin panel mode parity and render."""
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
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    compile_assembly,
    wall_scene,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.elements import (
    build_component,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.rail import (
    _wall_resonator,
)
from sensetwin.sensors.audio.pbr_engine.render.rigid.pulse import (
    RigidPulseMixin,
)

_WALL = (0.60, 0.40, 0.02)


def _event():
    return SimpleNamespace(
        time_s=0.005, energy_j=0.01, v_impact_m_s=1.0, tau_c_s=0.0003
    )


def _legacy_wall(material="hardwood"):
    mat = resolve_si_material(material)
    width, height, thickness = _WALL
    mass = mat.density_kg_m3 * width * height * thickness
    geom = BodyGeometrySpec(
        mat.name, "fixed_wall", mass, _WALL, thickness, "fixed_static"
    )
    return mat, _wall_resonator(
        mat, geom, np.asarray([[0.0, 0.0, 0.0]]), None, 1.0
    )


def test_wall_scene_builds_one_wall():
    spec = wall_scene()
    assert spec.name == "fixed_wall"
    assert [element.kind for element in spec.elements] == ["wall"]
    assert spec.elements[0].boundary == "clamped"
    assert spec.contact_ports == ("wall.p0",)


def test_wall_scene_matches_the_legacy_wall_frequencies():
    _, legacy = _legacy_wall()
    bank = compile_assembly(wall_scene()).bank
    assert bank.frequency_hz.size == legacy.frequency_hz.size
    np.testing.assert_allclose(
        np.sort(bank.frequency_hz),
        np.sort(legacy.frequency_hz),
        rtol=1.0e-12,
    )


def test_wall_scene_labels_are_plate_modes():
    bank = compile_assembly(wall_scene()).bank
    labels = [label.split(":", 1)[1] for label in bank.labels]
    assert labels == ["plate"] * bank.frequency_hz.size


def test_wall_scene_mass_matches_the_panel():
    mat = resolve_si_material("hardwood")
    component = build_component(wall_scene().elements[0])
    expected = (mat.density_kg_m3
                * _WALL[0] * _WALL[1] * _WALL[2])
    assert component.total_mass_kg == pytest.approx(expected)


def test_wall_scene_is_passive_and_radiates():
    bank = compile_assembly(wall_scene()).bank
    gamma = np.log(1000.0) / bank.rt60_s
    damping = 2.0 * bank.mass_kg * gamma
    radiated = 4.0 * np.pi * bank.radiation_magnitude ** 2 / AIR_IMPEDANCE
    assert float(np.sum(radiated)) <= float(np.sum(damping))
    assert np.all(radiated <= damping)
    assert np.all(bank.rt60_s > 0.0)


def test_wall_scene_uses_the_free_field_gain_scale():
    bank = compile_assembly(wall_scene()).bank
    # Independently solve the same variational form at higher order.
    from scipy.linalg import eigh
    from sensetwin.sensors.audio.pbr_engine.physics.modal.rail import (
        _wall_aperture, _wall_basis, _wall_stiffness,
    )

    mat = resolve_si_material("hardwood")
    mass = math.prod(_WALL) * mat.density_kg_m3
    geom = BodyGeometrySpec(mat.name, "fixed_wall", mass, _WALL,
                            _WALL[2], "fixed_static")
    order = bank.radiation_source.apertures[0].basis.order + 2
    basis = _wall_basis(geom, order)
    k, m, *_ = _wall_stiffness(mat, geom, basis)
    values, vectors = eigh(k, m, subset_by_index=(0, 0))
    hz = np.sqrt(values) / (2 * np.pi)
    _, gain, _ = _wall_aperture(
        geom, basis, hz, vectors[:order**2], np.zeros((1, 3)))
    np.testing.assert_allclose(bank.frequency_hz[0], hz[0], rtol=.001)
    np.testing.assert_allclose(bank.radiation_magnitude[0],
                               abs(gain[0]), rtol=.001)
    assert bank.rt60_s[0] > 0.0


def test_wall_scene_renders_finite_pressure():
    mat = resolve_si_material("hardwood")
    bank = compile_assembly(wall_scene()).bank
    audio = RigidPulseMixin._render_modal_impacts(
        bank, [_event()], 4800, 0.05, mat, mat
    )
    assert np.all(np.isfinite(audio))
    assert float(np.max(np.abs(audio))) > 0.0


def test_wall_scene_honours_the_mode_cap():
    bank = compile_assembly(wall_scene(max_modes=4)).bank
    assert bank.frequency_hz.size == 4


def test_a_wall_rejects_a_free_boundary():
    from sensetwin.sensors.audio.pbr_engine.physics.graph import (
        ElementSpec,
    )

    element = ElementSpec(
        "wall", "wall", "hardwood", _WALL, boundary="free",
        thickness_m=_WALL[2],
    )
    with pytest.raises(ValueError):
        build_component(element)


@pytest.mark.parametrize(
    "name", ["width_m", "height_m", "thickness_m"]
)
def test_wall_scene_rejects_non_positive_dimensions(name):
    with pytest.raises(ValueError):
        wall_scene(**{name: 0.0})
