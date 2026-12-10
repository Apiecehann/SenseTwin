"""Every scene says where another object may meet it."""
from __future__ import annotations

from dataclasses import replace

import pytest

from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    AssemblySpecError,
    ElementSpec,
    PortSpec,
    backed_rubber_scene,
    bowl_scene,
    box_scene,
    flat_plate_scene,
    flat_table_scene,
    loaded_porous_scene,
    porous_pad_scene,
    rail_scene,
    solid_block_scene,
    solid_cylinder_scene,
    solid_sphere_scene,
    stair_tread_scene,
    table_scene,
    vessel_scene,
    wall_scene,
    wire_rack_scene,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.spec import port_index

_TEMPLATES = (
    flat_plate_scene, flat_table_scene, table_scene, backed_rubber_scene,
    porous_pad_scene, loaded_porous_scene, solid_block_scene,
    solid_sphere_scene, wire_rack_scene, solid_cylinder_scene,
    stair_tread_scene, bowl_scene, vessel_scene, box_scene, rail_scene,
    wall_scene,
)


def _plate_spec(**spec_fields) -> AssemblySpec:
    ports = (PortSpec("p0", "point"),)
    element = ElementSpec("plate", "plate", "hardwood", (0.3, 0.2, 0.004),
                          boundary="free", thickness_m=0.004, ports=ports)
    return AssemblySpec((element,), (), **spec_fields)


def test_every_template_says_where_it_may_be_bound():
    for template in _TEMPLATES:
        spec = template()
        assert spec.support_ports, template.__name__
        refs = port_index(spec)
        for ref in spec.support_ports:
            assert ref in refs, (template.__name__, ref)


def test_a_plate_is_bound_where_it_is_struck():
    spec = flat_plate_scene()
    assert spec.support_ports == spec.contact_ports


def test_a_vessel_stands_on_its_rim_and_carries_on_its_lip():
    spec = vessel_scene()
    assert "floor.ring" in spec.support_ports
    assert "wall.top" in spec.support_ports
    assert "floor.ring" not in spec.contact_ports
    assert "floor.p0" not in spec.support_ports


def test_a_bowl_carries_on_its_lip():
    assert "bowl.rim" in bowl_scene().support_ports


def test_an_unknown_support_port_is_rejected():
    with pytest.raises(AssemblySpecError):
        _plate_spec(support_ports=("plate.ghost",))


def test_a_repeated_support_port_is_rejected():
    with pytest.raises(AssemblySpecError):
        _plate_spec(support_ports=("plate.p0", "plate.p0"))


def test_a_cavity_coordinate_cannot_be_bound():
    with pytest.raises(AssemblySpecError):
        replace(vessel_scene(), support_ports=("air.volume",))
