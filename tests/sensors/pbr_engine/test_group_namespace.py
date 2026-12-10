"""A group's ids carry their member, and a reference splits at the port."""
from __future__ import annotations

import pytest

from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    AssemblySpecError,
    ElementSpec,
    PortSpec,
    compile_assembly,
    flat_plate_scene,
    table_scene,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.spec import (
    port_index,
    split_port_ref,
)
from sensetwin.sensors.audio.pbr_engine.physics.group import (
    decode_display_name,
    display_id,
    merge,
    namespaced,
    ObjectPose,
)


def test_a_member_name_places_every_port():
    spec = namespaced("cup", flat_plate_scene())
    assert spec.name == "cup"
    assert [element.id for element in spec.elements] == ["cup.plate"]
    assert spec.contact_ports == ("cup.plate.p0",)
    assert spec.support_ports == ("cup.plate.p0",)


def test_a_junction_reference_follows_its_member():
    spec = namespaced("bench", table_scene())
    junction = spec.junctions[0]
    assert junction.id.startswith("bench.")
    assert junction.ports[0].startswith("bench.plate.")
    assert junction.ports[0] in port_index(spec)


def test_a_group_merges_its_members_into_one_assembly():
    group = merge((namespaced("cup", flat_plate_scene()),
                   namespaced("bench", table_scene())))
    refs = port_index(group)
    assert "cup.plate.p0" in refs
    assert "bench.plate.p0" in refs
    assert group.contact_ports == ("cup.plate.p0", "bench.plate.p0")
    assert group.name == "cup+bench"


def test_a_merged_group_compiles_with_every_member():
    group = merge((namespaced("cup", flat_plate_scene()),
                   namespaced("bench", table_scene())))
    compiled = compile_assembly(group)
    assert compiled.bank.frequency_hz.size > 0
    rows = compiled.port_rows
    assert rows["cup.plate.p0"] != rows["bench.plate.p0"]


def test_two_members_with_one_name_are_rejected():
    with pytest.raises(AssemblySpecError):
        merge((namespaced("cup", flat_plate_scene()),
               namespaced("cup", flat_plate_scene())))


def test_an_empty_group_is_rejected():
    with pytest.raises(AssemblySpecError):
        merge(())


def test_a_member_name_with_a_dot_is_rejected():
    with pytest.raises(AssemblySpecError):
        namespaced("cu.p", flat_plate_scene())


def test_a_port_id_with_a_dot_is_rejected():
    port = PortSpec("a.b", "point")
    element = ElementSpec("plate", "plate", "hardwood", (0.3, 0.2, 0.004),
                          thickness_m=0.004, ports=(port,))
    spec = AssemblySpec((element,), ())
    with pytest.raises(AssemblySpecError):
        namespaced("cup", spec)


def test_a_reference_splits_at_its_port():
    assert split_port_ref("cup.plate.p0") == ("cup.plate", "p0")
    assert split_port_ref("plate.p0") == ("plate", "p0")


def test_no_pose_keeps_the_original_port_records_bit_for_bit():
    scene = flat_plate_scene()
    placed = namespaced("cup", scene)
    assert placed.elements[0].ports is scene.elements[0].ports
    assert placed.elements[0].ports[0] is scene.elements[0].ports[0]
    assert placed.elements[0].ports[0].group_position is None
    assert placed.elements[0].group_face_position is None


def test_a_pose_fills_group_coordinates_and_keeps_local_geometry():
    port = PortSpec("p0", "point", position=(1.0, 2.0, 3.0),
                    normal=(1.0, 0.0, 0.0), direction=(0.0, 0.0, 1.0))
    element = ElementSpec("plate", "plate", "hardwood", (0.4, 0.2, 0.002),
                          thickness_m=0.002, ports=(port,))
    pose = ObjectPose(
        position=(10.0, 0.0, 0.0),
        rotation=((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    )
    placed = namespaced("cup", AssemblySpec((element,), ()), pose)
    placed_port = placed.elements[0].ports[0]
    assert placed_port.position == (1.0, 2.0, 3.0)
    assert placed_port.normal == (1.0, 0.0, 0.0)
    assert placed_port.direction == (0.0, 0.0, 1.0)
    assert placed_port.group_position == pytest.approx((8.0, 1.0, 3.0))
    assert placed_port.group_normal == pytest.approx((0.0, 1.0, 0.0))
    assert placed_port.group_direction == pytest.approx((0.0, 0.0, 1.0))


def test_display_ids_escape_plus_and_backslash_reversibly():
    assert display_id("A+B") == r"A\+B"
    assert display_id(r"A\B") == r"A\\B"
    assert decode_display_name(r"A\+B") == ("A+B",)
    assert decode_display_name(r"A\\B") == (r"A\B",)


def test_a_single_plus_id_cannot_collide_with_a_two_member_display():
    single = namespaced("A+B", flat_plate_scene())
    pair = merge((namespaced("A", flat_plate_scene()),
                  namespaced("B", flat_plate_scene())))
    assert single.name == r"A\+B"
    assert pair.name == "A+B"
    assert single.name != pair.name
    assert decode_display_name(pair.name) == ("A", "B")
