"""Authored group contacts use their own ported elements and modal rows."""
from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

import group_cases as cases
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.physics.bodies import (
    BodyGeometrySpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.contact_models import (
    contact_model_for_element,
    contact_model_for_shape,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    ElementSpec,
    PortSpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.group.contact_law import (
    compile_group_contact_law,
    resolve_contact_body,
    series_radius,
)
from sensetwin.sensors.audio.pbr_engine.physics.group.model import (
    GroupObjectError,
    ObjectPose,
)
from sensetwin.sensors.audio.pbr_engine.physics.group.plan import (
    compile_group_plan,
)
from sensetwin.sensors.audio.pbr_engine.physics.impact.contact_plan import (
    compile_contact_plan,
)
from sensetwin.sensors.audio.pbr_engine.physics.impact.fields import (
    ImpactEvent,
)


def _event(record, speed=None):
    mass = cases.MASS_KG / 2.0
    speed = math.sqrt(2.0 * 0.001 / mass) if speed is None else speed
    energy = 0.5 * mass * speed**2
    return DiscreteStrikeEvent(record.time_s, energy, speed, contact=record)


def _compile(objects, records, *, holds=()):
    preloads = tuple(cases.preload(hold) for hold in holds)
    plan = compile_group_plan(objects, holds, records, preloads=preloads)
    events = tuple(_event(record) for record in records)
    return plan, events, compile_group_contact_law(plan, events)


def _single(material="hardwood", radius=0.01):
    record = cases.strike("A.block.p0", "B.block.p0")
    objects = (
        cases.member("A", cases.block_scene(material=material)),
        cases.member("B", cases.block_scene(material="steel")),
    )
    return (*_compile(objects, (record,)), record)


def test_neutral_shape_and_element_vocabulary():
    expected = {
        "solid_block": "block", "solid_sphere": "sphere",
        "solid_cylinder": "cylinder", "wire_rack": "rack",
        "closed_hollow_box": "box", "thin_bowl_shell": "bowl",
        "open_cyl_vessel": "vessel", "flat_plate": "plate",
        "porous_mat": "porous_layer", "fixed_wall": "generic",
    }
    assert {shape: contact_model_for_shape(shape) for shape in expected} == (
        expected)
    geom = BodyGeometrySpec("steel", "solid_block", 1.0, (1.0, 1.0, 1.0))
    assert geom.contact_model == "block"
    solid = ElementSpec("s", "solid", "steel", (1.0, 1.0, 1.0),
                        solid_basis="sphere")
    assert contact_model_for_element(solid) == "sphere"
    assert contact_model_for_element(replace(solid, kind="rod")) == "generic"


def test_different_material_pairs_change_the_contact_law():
    wood = _single("hardwood")[2].contacts[0]
    foam = _single("soft_foam")[2].contacts[0]
    assert wood.law.e_star_pa != foam.law.e_star_pa
    assert wood.law.tau_c_s != foam.law.tau_c_s


def test_static_endpoint_uses_the_other_members_mass():
    plan, events, impact, _ = _single()
    record = plan.events[0]
    static = replace(plan.groups[0].group.members[0], is_static=True)
    group = replace(plan.groups[0].group, members=(static,))
    fixed = replace(plan, groups=(
        replace(plan.groups[0], group=group), *plan.groups[1:]))
    speed = events[0].v_impact_m_s
    energy = 0.5 * cases.MASS_KG * speed**2
    static_event = replace(events[0], energy_j=energy)
    contact = compile_group_contact_law(fixed, (static_event,)).contacts[0]
    assert contact.mass_eff_kg == pytest.approx(cases.MASS_KG)
    assert impact.contacts[0].mass_eff_kg == pytest.approx(cases.MASS_KG / 2)
    assert record.port_a == "A.block.p0"


def test_contact_body_position_uses_the_group_frame_port():
    record = cases.strike("A.plate.p0", "B.plate.p0")
    pose = ObjectPose(position=(1.0, 2.0, 3.0))
    objects = (
        cases.member("A", cases.plate_scene(points=((0.1, 0.0, 0.0),)),
                     pose=pose),
        cases.member("B", cases.plate_scene()),
    )
    plan = compile_group_plan(objects, (), (record,))
    body = resolve_contact_body(plan, record.port_a)
    assert body.position_m == pytest.approx((1.1, 2.0, 3.0))
    assert body.dims_m == objects[0].spec.elements[0].dims_m


def test_port_curvatures_are_in_series():
    first = cases.strike("A.block.p0", "B.block.p0")

    def scene(radius):
        base = cases.block_scene()
        element = replace(base.elements[0], ports=(
            replace(base.elements[0].ports[0], radius_m=radius),
            base.elements[0].ports[1],
        ))
        return replace(base, elements=(element,))

    plan = compile_group_plan((cases.member("A", scene(0.01)),
                               cases.member("B", scene(0.02))), (), (first,))
    a = resolve_contact_body(plan, first.port_a)
    b = resolve_contact_body(plan, first.port_b)
    assert series_radius(a, b) == pytest.approx(1.0 / 150.0)


def test_one_flat_end_keeps_the_other_curvature():
    plan, _, _, _ = _single()
    record = plan.events[0]
    first = resolve_contact_body(plan, record.port_a)
    second = replace(resolve_contact_body(plan, record.port_b),
                     contact_radius_m=None)
    assert series_radius(first, second) == pytest.approx(
        first.contact_radius_m)


def test_missing_port_curvature_is_refused():
    record = cases.strike("A.plate.p0", "B.plate.p0")
    objects = (cases.member("A", cases.port_scene(radius_m=None)),
               cases.member("B", cases.port_scene(radius_m=None)))
    plan = compile_group_plan(objects, (), (record,))
    with pytest.raises(GroupObjectError, match="curvature"):
        compile_group_contact_law(plan, (_event(record),))


def test_same_group_and_cross_group_ports_compile_per_event():
    inside = cases.strike("bench.plate.p0", "A.block.p0")
    objects = (cases.member("bench", cases.plate_scene()), cases.member("A"))
    holds = (cases.hold("bench.plate.p0", "A.block.p0"),)
    plan, _, impact = _compile(objects, (inside,), holds=holds)
    assert len(plan.routed) == 1
    assert len(impact.contacts) == 1

    outside = cases.strike("A.block.p0", "B.block.p0")
    split, _, cross = _compile(cases.split_objects(), (outside,),
                               holds=cases.split_holds())
    assert len(split.routed) == 2
    assert len(cross.contacts) == 1


def test_local_compliance_comes_from_the_group_port_pickup():
    plan, events, impact, _ = _single()
    record = plan.events[0]
    first = resolve_contact_body(plan, record.port_a)
    second = resolve_contact_body(plan, record.port_b)
    assert first.bank.mass_normalized_drives
    zero = lambda bank: replace(
        bank, per_event_pickup_gains=np.zeros_like(
            bank.per_event_pickup_gains))
    event = impact.contacts[0]
    bare = compile_contact_plan(
        first.material, second.material, first, second,
        zero(first.bank), zero(second.bank),
        (ImpactEvent(record.time_s, events[0].v_impact_m_s,
                     second.position_m, events[0].energy_j,
                     point_a=first.position_m),),
        pair_contact_radius_m=series_radius(first, second),
        resolved_geometry=True, scale_bank_pickups=False,
    ).contacts[0]
    assert event.law.tau_c_s != pytest.approx(bare.law.tau_c_s)


def test_group_banks_are_read_only_and_unchanged():
    plan, events, _, _ = _single()
    snapshots = []
    for group in plan.groups:
        bank = group.compiled.bank
        arrays = (bank.frequency_hz, bank.mass_kg, bank.radiation_gain,
                  bank.per_event_pickup_gains)
        snapshots.extend(array.copy() for array in arrays)
        for array in arrays:
            array.flags.writeable = False
    compile_group_contact_law(plan, events)
    actual = [array for group in plan.groups
              for array in (group.compiled.bank.frequency_hz,
                            group.compiled.bank.mass_kg,
                            group.compiled.bank.radiation_gain,
                            group.compiled.bank.per_event_pickup_gains)]
    for before, after in zip(snapshots, actual):
        np.testing.assert_array_equal(before, after)


def test_unsupported_element_contact_capability_is_refused():
    port = PortSpec("p0", "point", radius_m=0.01)
    rod = ElementSpec("rod", "rod", "steel", (0.2, 0.02, 0.02),
                      boundary="free", ports=(port,))
    scene = AssemblySpec((rod,), (), contact_ports=("rod.p0",),
                         support_ports=("rod.p0",))
    record = cases.strike("A.rod.p0", "B.block.p0")
    objects = (cases.member("A", scene), cases.member("B"))
    plan = compile_group_plan(objects, (), (record,))
    with pytest.raises(GroupObjectError, match="contact model"):
        compile_group_contact_law(plan, (_event(record),))


def test_non_point_contact_port_is_refused():
    port = PortSpec("p0", "area", radius_m=0.01)
    plate = ElementSpec("plate", "plate", "steel", (0.1, 0.1, 0.01),
                        boundary="free", thickness_m=0.01, ports=(port,))
    scene = AssemblySpec((plate,), (), contact_ports=("plate.p0",),
                         support_ports=("plate.p0",))
    record = cases.strike("A.plate.p0", "B.block.p0")
    objects = (cases.member("A", scene), cases.member("B"))
    plan = compile_group_plan(objects, (), (record,))
    with pytest.raises(GroupObjectError, match="point"):
        compile_group_contact_law(plan, (_event(record),))


def test_plastic_recoil_is_reported_as_drive_scale():
    plan, _, impact, _ = _single("stainless_steel")
    record = plan.events[0]
    hard = _event(record, speed=math.sqrt(2.0 * 0.001 / 0.1))
    soft = _event(record, speed=1000.0)
    elastic = compile_group_contact_law(plan, (hard,)).contacts[0]
    plastic = compile_group_contact_law(plan, (soft,)).contacts[0]
    assert 0.0 < plastic.drive_scale < elastic.drive_scale < 1.0
    assert impact.contacts[0].drive_scale < 1.0
