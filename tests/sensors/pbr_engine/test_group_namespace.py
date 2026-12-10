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
    merge,
    namespaced,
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
