"""The flat-table scene and the support/contact junctions."""
from __future__ import annotations

import math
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
    AssemblySpec,
    AssemblySpecError,
    ContactProfile,
    ElementSpec,
    JunctionSpec,
    PlateProfile,
    PortSpec,
    compile_assembly,
    flat_plate_scene,
    flat_table_scene,
)
from sensetwin.sensors.audio.pbr_engine.render.rigid.pulse import (
    RigidPulseMixin,
)

_A, _B, _T = 0.6, 0.4, 0.005
_POINTS = ((0.0, 0.0, 0.0), (0.1, 0.05, 0.0))
_LEGS = (
    (-0.28, -0.18, 0.0), (0.28, -0.18, 0.0),
    (-0.28, 0.18, 0.0), (0.28, 0.18, 0.0),
)


def _legacy(material, support, points):
    mat = resolve_si_material(material)
    mass = mat.density_kg_m3 * _A * _B * _T
    geom = BodyGeometrySpec(
        mat.name, "flat_table", mass, (_A, _B, _T), _T, support
    )
    return mat, compile_body_resonator(
        mat, geom, strike_points=list(points)
    )


def _scene(material, support, points):
    return compile_assembly(flat_table_scene(
        material=material, dims_m=(_A, _B, _T), thickness_m=_T,
        support=support, points=points,
    )).bank


def _assert_table_bank(bank, legacy):
    mass = legacy.mass_kg
    np.testing.assert_allclose(
        bank.frequency_hz, legacy.frequency_hz, rtol=1.0e-12
    )
    np.testing.assert_allclose(bank.rt60_s, legacy.rt60_s, rtol=1.0e-12)
    np.testing.assert_allclose(
        bank.gain_rad * np.sqrt(mass), legacy.gain_rad, rtol=1.0e-12
    )
    np.testing.assert_allclose(
        bank.per_event_pickup_gains * np.sqrt(mass)[None, :],
        legacy.per_event_pickup_gains, rtol=1.0e-12, atol=1.0e-15,
    )
    np.testing.assert_allclose(
        bank.loss_eta, legacy.loss_eta, rtol=1.0e-12
    )


@pytest.mark.parametrize("material", ["steel", "hardwood"])
@pytest.mark.parametrize(
    "support", ["free", "table_resting", "fixed_static", "edge_clamped"]
)
def test_flat_table_scene_matches_the_legacy_bank(material, support):
    _, legacy = _legacy(material, support, _POINTS)
    _assert_table_bank(_scene(material, support, _POINTS), legacy)


def test_flat_table_scene_render_matches_the_legacy_kernel():
    mat, legacy = _legacy("steel", "table_resting", _POINTS)
    bank = _scene("steel", "table_resting", _POINTS)
    event = SimpleNamespace(
        time_s=0.005, energy_j=0.01, v_impact_m_s=1.0, tau_c_s=0.0003
    )
    legacy_audio = RigidPulseMixin._render_modal_impacts(
        legacy, [event], 4800, 0.05, mat, mat
    )
    scene_audio = RigidPulseMixin._render_modal_impacts(
        bank, [event], 4800, 0.05, mat, mat
    )
    scale = max(float(np.max(np.abs(legacy_audio))), 1.0e-300)
    assert float(np.max(np.abs(scene_audio - legacy_audio))) <= 1.0e-9 * scale


def test_flat_table_scene_has_no_legs_by_default():
    spec = flat_table_scene()
    assert len(spec.elements) == 1
    assert spec.junctions == ()


def test_flat_table_scene_turns_each_leg_into_a_support():
    spec = flat_table_scene(material="steel", supports=_LEGS)
    assert len(spec.junctions) == len(_LEGS)
    assert {junction.kind for junction in spec.junctions} == {"support"}
    ids = {port.id for port in spec.elements[0].ports}
    assert {f"s{index}" for index in range(len(_LEGS))} <= ids


def test_support_junctions_raise_the_table_modes():
    free = compile_assembly(flat_table_scene(material="steel")).bank
    table = compile_assembly(flat_table_scene(
        material="steel", supports=_LEGS
    )).bank
    assert table.frequency_hz[0] > free.frequency_hz[0]


def test_a_stiff_support_converges_to_a_ground_constraint():
    base = flat_plate_scene(
        material="steel", dims_m=(0.4, 0.2, 0.002),
        support="edge_clamped", points=((0.0, 0.0, 0.0),),
    )
    ground = AssemblySpec(
        base.elements,
        (JunctionSpec("fix", "ground", ("plate.p0",)),),
        contact_ports=base.contact_ports,
    )
    support = AssemblySpec(
        base.elements,
        (JunctionSpec(
            "leg", "support", ("plate.p0",),
            stiffness_n_m=1.0e12, damping_ns_m=0.0,
        ),),
        contact_ports=base.contact_ports,
    )
    grounded = compile_assembly(ground).bank
    supported = compile_assembly(support).bank
    np.testing.assert_allclose(
        supported.frequency_hz[:8], grounded.frequency_hz[:8],
        rtol=1.0e-4,
    )


def _coupled(kind, **kwargs):
    table = ElementSpec(
        "table", "plate", "steel", (0.6, 0.4, 0.005),
        boundary="clamped", thickness_m=0.005,
        ports=(PortSpec("top", "point"),),
    )
    body = ElementSpec(
        "object", "plate", "steel", (0.1, 0.08, 0.01),
        boundary="clamped", thickness_m=0.01,
        ports=(PortSpec("foot", "point"),
               PortSpec("strike", "point", position=(0.0, 0.0, 0.005))),
    )
    junction = JunctionSpec(
        "joint", kind, ("object.foot", "table.top"), **kwargs
    )
    return AssemblySpec(
        (table, body), (junction,), contact_ports=("object.strike",)
    )


def test_contact_matches_a_spring_with_the_same_values():
    values = {"stiffness_n_m": 1.0e5, "damping_ns_m": 10.0}
    contact = compile_assembly(_coupled("contact", **values)).bank
    spring = compile_assembly(_coupled("spring", **values)).bank
    np.testing.assert_array_equal(
        contact.frequency_hz, spring.frequency_hz
    )
    np.testing.assert_array_equal(contact.rt60_s, spring.rt60_s)
    np.testing.assert_array_equal(
        contact.per_event_pickup_gains, spring.per_event_pickup_gains
    )


def test_contact_profile_matches_its_linearized_values():
    profile = ContactProfile(load_n=10.0, radius_m=0.01)
    mat = resolve_si_material("steel")
    modulus = 1.0 / (2.0 * (1.0 - mat.poisson ** 2)
                     / mat.contact_modulus_pa)
    hertz = 4.0 / 3.0 * modulus * math.sqrt(profile.radius_m)
    stiffness = (1.5 * hertz
                 * math.sqrt((profile.load_n / hertz) ** (2.0 / 3.0)))
    table_mass = mat.density_kg_m3 * 0.6 * 0.4 * 0.005
    object_mass = mat.density_kg_m3 * 0.1 * 0.08 * 0.01
    reduced = table_mass * object_mass / (table_mass + object_mass)
    damping = (2.0 * profile.damping_ratio
               * math.sqrt(stiffness * reduced))
    derived = compile_assembly(_coupled(
        "contact", contact_profile=profile
    )).bank
    explicit = compile_assembly(_coupled(
        "spring", stiffness_n_m=stiffness, damping_ns_m=damping
    )).bank
    np.testing.assert_allclose(
        derived.frequency_hz, explicit.frequency_hz, rtol=1.0e-12
    )
    np.testing.assert_allclose(
        derived.rt60_s, explicit.rt60_s, rtol=1.0e-12
    )


def test_contact_profile_stiffens_with_the_static_load():
    low = compile_assembly(_coupled(
        "contact", contact_profile=ContactProfile(
            load_n=1.0, radius_m=0.01
        ),
    )).bank
    high = compile_assembly(_coupled(
        "contact", contact_profile=ContactProfile(
            load_n=100.0, radius_m=0.01
        ),
    )).bank
    assert high.frequency_hz[0] > low.frequency_hz[0]
    assert np.all(np.isfinite(high.frequency_hz))


def test_a_contact_profile_needs_a_positive_load():
    with pytest.raises(ValueError):
        ContactProfile(load_n=0.0, radius_m=0.01)


def test_a_table_scene_composes_with_a_contacting_object():
    table = flat_table_scene(material="steel", supports=_LEGS)
    body = ElementSpec(
        "object", "plate", "steel", (0.1, 0.08, 0.01),
        boundary="clamped", thickness_m=0.01,
        ports=(PortSpec("foot", "point"),
               PortSpec("strike", "point", position=(0.0, 0.0, 0.005))),
    )
    contact = JunctionSpec(
        "contact", "contact", ("object.foot", "plate.p0"),
        contact_profile=ContactProfile(load_n=10.0, radius_m=0.01),
    )
    spec = AssemblySpec(
        (table.elements[0], body), table.junctions + (contact,),
        contact_ports=("object.strike",),
    )
    bank = compile_assembly(spec).bank
    assert len(bank.frequency_hz) > 0
    assert np.all(np.isfinite(bank.frequency_hz))


def test_a_support_needs_stiffness_or_damping():
    base = flat_plate_scene(points=((0.0, 0.0, 0.0),))
    with pytest.raises(AssemblySpecError):
        AssemblySpec(
            base.elements,
            (JunctionSpec("leg", "support", ("plate.p0",)),),
            contact_ports=base.contact_ports,
        )


def test_a_contact_profile_is_rejected_on_a_support():
    base = flat_plate_scene(points=((0.0, 0.0, 0.0),))
    with pytest.raises(AssemblySpecError):
        AssemblySpec(
            base.elements,
            (JunctionSpec(
                "leg", "support", ("plate.p0",),
                stiffness_n_m=1.0,
                contact_profile=ContactProfile(load_n=1.0, radius_m=0.01),
            ),),
            contact_ports=base.contact_ports,
        )


def test_a_contact_takes_exactly_two_ports():
    base = flat_plate_scene(points=((0.0, 0.0, 0.0),))
    with pytest.raises(AssemblySpecError):
        AssemblySpec(
            base.elements,
            (JunctionSpec(
                "joint", "contact", ("plate.p0",),
                stiffness_n_m=1.0,
            ),),
            contact_ports=base.contact_ports,
        )


def test_an_isotropic_plate_cannot_be_clamped():
    element = ElementSpec(
        "plate", "plate", "steel", (0.4, 0.2, 0.002),
        boundary="clamped", thickness_m=0.002,
        ports=(PortSpec("p0", "point"),),
        profile=PlateProfile(isotropic_basis=True),
    )
    spec = AssemblySpec((element,), (), contact_ports=("plate.p0",))
    with pytest.raises(ValueError):
        compile_assembly(spec)
