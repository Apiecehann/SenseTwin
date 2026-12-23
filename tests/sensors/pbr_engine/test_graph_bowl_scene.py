"""The bowl scene: one spherical-cap shell with legacy mode parity."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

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
    bowl_scene,
    compile_assembly,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.plate import (
    _plate_scale,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.shell import _shell_modes
from sensetwin.sensors.audio.pbr_engine.render.rigid.pulse import (
    RigidPulseMixin,
)

_RADIUS, _HEIGHT, _THICKNESS = 0.08, 0.04, 0.004
_SUPPORT = {"free": "free", "clamped": "edge_clamped"}


def _legacy(boundary: str, material: str = "ceramic"):
    mat = resolve_si_material(material)
    cap = (_RADIUS ** 2 + _HEIGHT ** 2) / (2.0 * _HEIGHT)
    area = 2.0 * math.pi * cap * _HEIGHT
    mass = mat.density_kg_m3 * area * _THICKNESS
    geom = BodyGeometrySpec(
        mat.name, "thin_bowl_shell", mass,
        (_RADIUS, _HEIGHT, _THICKNESS), _THICKNESS, _SUPPORT[boundary],
    )
    return mat, compile_body_resonator(
        mat, geom, strike_points=[(_RADIUS, 0.0, _HEIGHT)],
        resolved_contact=False,
    )


def _event():
    return SimpleNamespace(
        time_s=0.005, energy_j=0.01, v_impact_m_s=1.0, tau_c_s=0.0003
    )


def test_bowl_scene_builds_one_cap():
    spec = bowl_scene()
    assert spec.name == "thin_bowl"
    assert [element.kind for element in spec.elements] == ["cap"]
    element = spec.elements[0]
    assert element.thickness_m == _THICKNESS
    assert element.boundary == "free"
    assert spec.junctions == ()
    assert spec.contact_ports == ("bowl.p0",)
    assert [port.kind for port in element.ports] == ["point", "ring"]


@pytest.mark.parametrize("boundary", ["free", "clamped"])
def test_bowl_scene_matches_the_legacy_mode_frequencies(boundary):
    _, legacy = _legacy(boundary)
    bank = compile_assembly(bowl_scene(boundary=boundary)).bank
    assert bank.frequency_hz.size == legacy.frequency_hz.size
    np.testing.assert_allclose(
        np.sort(bank.frequency_hz),
        np.sort(legacy.frequency_hz),
        rtol=1.0e-12,
    )


def test_bowl_scene_labels_keep_the_three_mode_families():
    bank = compile_assembly(bowl_scene()).bank
    labels = [label.split(":", 1)[1] for label in bank.labels]
    count = labels.count("shell")
    assert count > 5
    assert labels.count("axial_shell") == count
    assert labels.count("axisymmetric") == 1


def test_bowl_scene_axisymmetric_mode_matches_the_cap_formula():
    mat = resolve_si_material("ceramic")
    cap = (_RADIUS ** 2 + _HEIGHT ** 2) / (2.0 * _HEIGHT)
    breath = (mat.wave_speed_m_s
              / (2.0 * math.pi * cap
                 * math.sqrt(1.0 - mat.poisson ** 2)))
    expected = math.hypot(
        breath, _plate_scale(mat, _THICKNESS) / _RADIUS ** 2
    )
    bank = compile_assembly(bowl_scene()).bank
    nearest = float(bank.frequency_hz[
        np.argmin(np.abs(bank.frequency_hz - expected))
    ])
    assert nearest == pytest.approx(expected, rel=1.0e-12)


def test_bowl_scene_is_passive_and_radiates():
    from sensetwin.sensors.audio.pbr_engine.physics.graph.elements import (
        build_component,
    )

    scene = bowl_scene()
    bank = compile_assembly(scene).bank
    component = build_component(scene.elements[0])
    radiated = bank.loss_eta - component.damping_eta
    assert np.all(radiated >= 0.0)
    assert np.all(radiated <= bank.loss_eta)
    assert np.all(bank.rt60_s > 0.0)


def test_bowl_scene_renders_finite_pressure():
    mat = resolve_si_material("ceramic")
    bank = compile_assembly(bowl_scene()).bank
    audio = RigidPulseMixin._render_modal_impacts(
        bank, [_event()], 4800, 0.05, mat, mat
    )
    assert np.all(np.isfinite(audio))
    assert float(np.max(np.abs(audio))) > 0.0


def test_bowl_scene_port_mobility_is_reciprocal():
    points = ((_RADIUS, 0.0, _HEIGHT), (0.0, _RADIUS, _HEIGHT))
    bank = compile_assembly(bowl_scene(points=points)).bank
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


def test_bowl_scene_rejects_an_unsupported_boundary():
    with pytest.raises(ValueError):
        compile_assembly(bowl_scene(boundary="simply_supported"))


@pytest.mark.parametrize(
    "name", ["radius_m", "height_m", "thickness_m"]
)
def test_bowl_scene_rejects_non_positive_dimensions(name):
    with pytest.raises(ValueError):
        bowl_scene(**{name: 0.0})


def test_aluminum_shell_axial_family_uses_the_first_half_wave():
    mat = resolve_si_material("aluminum")
    radius, height, thickness = 0.07, 0.155, 0.003
    mass = mat.density_kg_m3*2*math.pi*radius*height*thickness
    geom = BodyGeometrySpec(
        mat.name, "open_cyl_vessel", mass,
        (radius, height, thickness), thickness, "free",
    )
    _, axial, _, _ = _shell_modes(mat, geom, None)
    np.testing.assert_allclose(
        axial[:5], [3952.950, 2676.885, 3002.080, 4158.335, 5758.445],
        rtol=1.0e-6,
    )


def test_a_cap_cannot_own_an_area_port():
    element = ElementSpec(
        "bowl", "cap", "ceramic", (_RADIUS, _HEIGHT, _THICKNESS),
        boundary="free", thickness_m=_THICKNESS,
        ports=(PortSpec("area", "area"),),
    )
    with pytest.raises(AssemblySpecError):
        AssemblySpec((element,), ())
