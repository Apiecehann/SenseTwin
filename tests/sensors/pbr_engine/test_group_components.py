"""A group is one connected component of the sustained contacts."""
from __future__ import annotations

from dataclasses import replace

import pytest

import group_cases as cases
from sensetwin.sensors.audio.pbr_engine.core.contact_record import (
    ContactRecord,
)
from sensetwin.sensors.audio.pbr_engine.physics.group import (
    GroupObjectError,
    components,
    local_ref,
    object_of,
    shared_members,
)


def _ids(part):
    return [member.id for member in part.members]


def test_a_reference_names_its_object_and_its_own_port():
    assert object_of("bench.plate.p0") == "bench"
    assert local_ref("bench.plate.p0") == "plate.p0"
    with pytest.raises(GroupObjectError):
        object_of("plate.p0")
    with pytest.raises(GroupObjectError):
        local_ref("bench")


def test_a_chain_is_one_contact_set():
    parts = components(cases.chain_objects(), cases.chain_holds())
    assert len(parts) == 1
    assert parts[0].id == "A+B+C"
    assert _ids(parts[0]) == ["A", "B", "C"]
    assert len(parts[0].pairs) == 2


def test_two_unconnected_pairs_are_two_sets():
    objects = (cases.member("A"), cases.member("B"),
               cases.member("C"), cases.member("D"))
    holds = (cases.hold("B.block.p0", "A.block.p0"),
             cases.hold("D.block.p0", "C.block.p0"))
    parts = components(objects, holds)
    assert [part.id for part in parts] == ["A+B", "C+D"]


def test_two_blocks_on_one_bench_are_one_group():
    parts = components(cases.bench_objects(), cases.bench_holds())
    assert [part.id for part in parts] == ["A+B+bench"]
    assert _ids(parts[0]) == ["A", "B", "bench"]
    assert shared_members(parts) == ()


def test_two_disconnected_benches_are_two_groups():
    parts = components(cases.split_objects(), cases.split_holds())
    assert [part.id for part in parts] == ["A+bench_a", "B+bench_b"]


def test_one_block_held_by_two_candidates_is_one_group():
    objects = (
        cases.member("bench_a", cases.plate_scene()),
        cases.member("bench_b", cases.plate_scene()),
        cases.member("A"),
    )
    holds = (
        cases.hold("bench_a.plate.p0", "A.block.p0"),
        cases.hold("bench_b.plate.p0", "A.block.p1"),
    )
    parts = components(objects, holds)
    assert [part.id for part in parts] == ["A+bench_a+bench_b"]
    assert _ids(parts[0]) == ["A", "bench_a", "bench_b"]


def test_no_member_appears_in_two_groups_of_one_interval():
    parts = components(cases.split_objects(), cases.split_holds())
    assert shared_members(parts) == ()


def test_two_intervals_each_form_their_own_group():
    first = components(
        (cases.member("bench", cases.plate_scene()), cases.member("A")),
        (cases.hold("bench.plate.p0", "A.block.p0"),),
    )
    second = components(
        (cases.member("bench", cases.plate_scene()), cases.member("B")),
        (cases.hold("bench.plate.p0", "B.block.p0"),),
    )
    assert [part.id for part in first] == ["A+bench"]
    assert [part.id for part in second] == ["B+bench"]
    assert shared_members(first) == ()
    assert shared_members(second) == ()


def test_an_object_with_no_contact_is_its_own_set():
    parts = components((cases.member("A"),))
    assert [part.id for part in parts] == ["A"]
    assert parts[0].pairs == ()


def test_a_plus_in_one_object_id_cannot_collide_with_a_group_display():
    single = components((cases.member("A+B"),))
    pair = components((cases.member("A"), cases.member("B")),
                      (cases.hold("B.block.p0", "A.block.p0"),))
    assert single[0].id == r"A\+B"
    assert pair[0].id == "A+B"
    assert single[0].id != pair[0].id


def test_a_duplicate_member_id_is_rejected():
    with pytest.raises(GroupObjectError):
        components((cases.member("A"), cases.member("A")))


def test_a_strike_is_not_a_sustained_contact():
    record = cases.strike("A.block.p0", "B.block.p0")
    with pytest.raises(GroupObjectError):
        components((cases.member("A"),), (record,))


def test_a_measurement_is_not_a_contact():
    record = ContactRecord(time_s=0.0, kind="measurement")
    with pytest.raises(GroupObjectError):
        components((cases.member("A"),), (record,))


def test_a_contact_with_one_port_is_rejected():
    record = ContactRecord(
        time_s=0.0, kind="hold",
        intervals=((0.0, 0.5, 1.0, 0.0),), port_a="", port_b="A.block.p0",
    )
    with pytest.raises(GroupObjectError):
        components((cases.member("A"),), (record,))


def test_an_unknown_object_is_rejected():
    with pytest.raises(GroupObjectError):
        components(
            (cases.member("A"),),
            (cases.hold("ghost.block.p0", "A.block.p0"),),
        )


def test_an_unknown_port_is_rejected():
    with pytest.raises(GroupObjectError):
        components(
            (cases.member("A"),),
            (cases.hold("A.block.nope", "A.block.p0"),),
        )


def test_a_port_the_scene_did_not_open_for_binding_is_rejected():
    closed = replace(cases.block_scene(), support_ports=("block.p0",))
    with pytest.raises(GroupObjectError):
        components(
            (cases.member("A", closed), cases.member("B")),
            (cases.hold("A.block.p1", "B.block.p0"),),
        )


def test_one_contact_stated_twice_is_rejected():
    record = cases.hold("B.block.p0", "A.block.p0")
    with pytest.raises(GroupObjectError):
        components((cases.member("A"), cases.member("B")),
                   (record, record))


def test_one_port_bound_twice_in_a_set_is_rejected():
    holds = (
        cases.hold("A.block.p0", "B.block.p0"),
        cases.hold("A.block.p0", "C.block.p0"),
        cases.hold("B.block.p0", "C.block.p1"),
    )
    with pytest.raises(GroupObjectError):
        components(cases.chain_objects(), holds)


def test_a_contact_that_names_one_port_twice_is_rejected():
    with pytest.raises(GroupObjectError):
        components(
            (cases.member("A"),),
            (cases.hold("A.block.p0", "A.block.p0"),),
        )


def test_a_contact_inside_one_member_is_rejected():
    with pytest.raises(GroupObjectError):
        components(
            (cases.member("A"),),
            (cases.hold("A.block.p0", "A.block.p1"),),
        )


def test_the_members_of_a_set_carry_their_own_scenes():
    parts = components(cases.chain_objects(), cases.chain_holds())
    assert {
        member.id: member.spec.elements[0].id
        for member in parts[0].members
    } == {"A": "block", "B": "block", "C": "block"}
    assert isinstance(parts[0].members[0], type(cases.member("Z")))


def test_an_empty_object_list_is_rejected():
    with pytest.raises(GroupObjectError):
        components(())
