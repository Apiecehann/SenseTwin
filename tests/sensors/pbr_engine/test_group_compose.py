"""Compose a contact set into one namespaced assembly."""
from __future__ import annotations

import pytest

import group_cases as cases
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    compile_assembly,
    table_scene,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.spec import port_index
from sensetwin.sensors.audio.pbr_engine.physics.group import (
    BoundaryLoad,
    ContactComponent,
    Group,
    GroupContact,
    GroupObjectError,
    ObjectPose,
    boundary_load,
    components,
    compose_group,
    contacts,
)


def _group(*members, contacts=(), group_id="A+bench"):
    return Group(group_id, tuple(members), tuple(contacts))


def test_every_element_and_port_carries_its_member_name():
    part = ContactComponent(
        "A+bench",
        (cases.member("A"), cases.member("bench", cases.plate_scene())),
        (),
    )
    spec = compose_group(_group(*part.members))
    assert [element.id for element in spec.elements] == [
        "A.block", "bench.plate",
    ]
    assert spec.contact_ports == (
        "A.block.p0", "A.block.p1", "bench.plate.p0",
    )
    assert spec.support_ports == (
        "A.block.p0", "A.block.p1", "bench.plate.p0",
    )
    assert spec.name == "A+bench"
    assert compile_assembly(spec).bank.frequency_hz.size > 0


def test_a_held_contact_becomes_one_junction_with_its_profile():
    entry = GroupContact(
        "bench.plate.p0", "A.block.p0", (0.0, 0.0, 0.0), 12.5, 0.0075,
    )
    spec = compose_group(_group(
        cases.member("A"), cases.member("bench", cases.plate_scene()),
        contacts=(entry,),
    ))
    contact = [
        junction for junction in spec.junctions
        if junction.kind == "contact"
    ]
    assert len(contact) == 1
    assert contact[0].ports == ("bench.plate.p0", "A.block.p0")
    assert contact[0].contact_profile.load_n == pytest.approx(12.5)
    assert contact[0].contact_profile.radius_m == pytest.approx(0.0075)
    assert compile_assembly(spec).bank.frequency_hz.size > 0


def test_a_members_own_support_junction_survives():
    entry = GroupContact(
        "bench.plate.p0", "A.block.p0", (0.0, 0.0, 0.0), 20.0, 0.01,
    )
    spec = compose_group(_group(
        cases.member("A"),
        cases.member("bench", table_scene()),
        contacts=(entry,), group_id="A+bench",
    ))
    kinds = [junction.kind for junction in spec.junctions]
    assert "support" in kinds
    refs = port_index(spec)
    for junction in spec.junctions:
        assert all(ref in refs for ref in junction.ports)


def test_a_separated_point_contact_is_rejected():
    bench = cases.member("bench", cases.plate_scene())
    block = cases.member("A", position=(0.25, 0.0, 0.5))
    part = ContactComponent(
        "A+bench", (block, bench),
        (("bench.plate.p0", "A.block.p0"),),
    )
    with pytest.raises(GroupObjectError, match="coincide"):
        contacts(part)
    pair = contacts(part, validate_geometry=False)[0]
    assert pair.position_m == pytest.approx((0.25, 0.0, 0.5))


def test_a_coincident_point_contact_keeps_its_placed_position():
    bench = cases.member("bench", cases.plate_scene(
        points=((0.25, 0.0, 0.0),)))
    block = cases.member("A", position=(0.25, 0.0, 0.0))
    part = ContactComponent(
        "A+bench", (block, bench),
        (("bench.plate.p0", "A.block.p0"),),
    )
    pair = contacts(part)[0]
    assert pair.position_m == pytest.approx((0.25, 0.0, 0.0))


def test_a_contact_normal_follows_the_rotated_face_normals():
    pose = ObjectPose(
        rotation=((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)))
    bench = cases.member("bench", cases.plate_scene(), pose=pose)
    block = cases.member("A", pose=pose)
    record = cases.hold("bench.plate.p0", "A.block.p0",
                        normal=(0.0, -1.0, 0.0))
    part = components((bench, block), (record,))[0]
    assert contacts(part)[0].position_m == pytest.approx((0.0, 0.0, 0.0))


def test_a_contact_normal_not_collinear_with_both_faces_is_rejected():
    bench = cases.member("bench", cases.plate_scene())
    block = cases.member("A")
    record = cases.hold("bench.plate.p0", "A.block.p0",
                        normal=(1.0, 0.0, 0.0))
    part = components((bench, block), (record,))[0]
    with pytest.raises(GroupObjectError, match="collinear"):
        contacts(part)
    assert contacts(part, validate_geometry=False)[0].kind == "contact"


def test_the_pair_radius_is_the_series_of_the_two_radii():
    bench = cases.member("bench", cases.port_scene(radius_m=0.01))
    block = cases.member("A", cases.port_scene(radius_m=0.03))
    part = ContactComponent(
        "A+bench", (bench, block),
        (("bench.plate.p0", "A.plate.p0"),),
    )
    assert contacts(part)[0].radius_m == pytest.approx(0.0075)


def test_a_line_pair_uses_the_series_line_stiffness():
    supported = cases.member("A", cases.line_scene(stiffness=1000.0))
    bench = cases.member("B", cases.line_scene(stiffness=3000.0))
    part = ContactComponent(
        "A+B", (supported, bench),
        (("A.plate.rail", "B.plate.rail"),),
    )
    pair = contacts(part)[0]
    assert pair.line_stiffness_n_m2 == pytest.approx(750.0)
    assert pair.radius_m is None


def test_a_line_pair_with_no_stiffness_is_rejected():
    supported = cases.member("A", cases.line_scene())
    bench = cases.member("B", cases.line_scene())
    part = ContactComponent(
        "A+B", (supported, bench),
        (("A.plate.rail", "B.plate.rail"),),
    )
    with pytest.raises(GroupObjectError, match="line stiffness"):
        contacts(part)


def test_one_flat_face_states_the_other_radius():
    bench = cases.member("bench", cases.port_scene(radius_m=0.02))
    block = cases.member("A", cases.port_scene(radius_m=None))
    part = ContactComponent(
        "A+bench", (bench, block),
        (("bench.plate.p0", "A.plate.p0"),),
    )
    assert contacts(part)[0].radius_m == pytest.approx(0.02)


def test_a_contact_whose_faces_state_no_radius_is_rejected():
    bench = cases.member("bench", cases.port_scene(radius_m=None))
    block = cases.member("A", cases.port_scene(radius_m=None))
    part = ContactComponent(
        "A+bench", (bench, block),
        (("bench.plate.p0", "A.plate.p0"),),
    )
    with pytest.raises(GroupObjectError):
        contacts(part)


def test_a_port_the_scene_did_not_open_for_binding_is_rejected():
    closed = cases.member("A", cases.port_scene(support=False))
    bench = cases.member("bench", cases.plate_scene())
    part = ContactComponent(
        "A+bench", (closed, bench),
        (("bench.plate.p0", "A.plate.p0"),),
    )
    with pytest.raises(GroupObjectError):
        contacts(part)


def test_an_unknown_port_is_rejected_by_composition():
    bench = cases.member("bench", cases.plate_scene())
    block = cases.member("A")
    part = ContactComponent(
        "A+bench", (bench, block),
        (("bench.plate.p0", "A.block.nope"),),
    )
    with pytest.raises(GroupObjectError):
        contacts(part)


def test_an_unknown_member_is_rejected_by_composition():
    bench = cases.member("bench", cases.plate_scene())
    part = ContactComponent(
        "A+bench", (bench,),
        (("bench.plate.p0", "A.block.p0"),),
    )
    with pytest.raises(GroupObjectError):
        contacts(part)


def test_a_boundary_load_is_placed_at_its_port():
    block = cases.member("A", position=(0.0, 0.0, 0.2))
    load = BoundaryLoad("A.block.p0", (0.0, 0.0, -5.0))
    applied = boundary_load(block, load)
    assert applied.force_n == pytest.approx((0.0, 0.0, -5.0))
    assert applied.position_m == pytest.approx((0.0, 0.0, 0.2))


def test_a_boundary_load_on_another_member_is_rejected():
    block = cases.member("A")
    load = BoundaryLoad("B.block.p0", (0.0, 0.0, -5.0))
    with pytest.raises(GroupObjectError):
        boundary_load(block, load)


def test_composition_and_boundary_loads_apply_a_pose_only_once():
    scene = cases.plate_scene(points=((1.0, 0.0, 0.0),))
    pose = ObjectPose(
        position=(0.0, 0.0, 0.2),
        rotation=((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    )
    block = cases.member("A", scene, pose=pose)
    spec = compose_group(_group(block))
    applied = boundary_load(block, BoundaryLoad("A.plate.p0", (0.0, 0.0, -5.0)))
    port = spec.elements[0].ports[0]
    assert port.position == (1.0, 0.0, 0.0)
    assert port.group_position == pytest.approx((0.0, 1.0, 0.2))
    assert applied.position_m == pytest.approx((0.0, 1.0, 0.2))


def test_three_members_compose_one_assembly():
    members = cases.chain_objects()
    entries = (
        GroupContact(
            "B.block.p0", "A.block.p0", (0.0, 0.0, 0.0), 2.9, 0.005,
        ),
        GroupContact(
            "C.block.p0", "B.block.p1", (0.0, 0.0, 0.0), 5.9, 0.005,
        ),
    )
    spec = compose_group(_group(*members, contacts=entries,
                                group_id="A+B+C"))
    assert [element.id for element in spec.elements] == [
        "A.block", "B.block", "C.block",
    ]
    assert len(spec.junctions) == 2
    assert compile_assembly(spec).bank.frequency_hz.size > 0
