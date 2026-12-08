"""Schema validation for the assembly graph."""
from __future__ import annotations

import pytest

from sensetwin.sensors.audio.pbr_engine.physics.graph.spec import (
    AssemblySpec,
    AssemblySpecError,
    ElementSpec,
    JunctionSpec,
    PortSpec,
    port_index,
    split_port_ref,
)


def _plate(ports=None, kind="plate", dims=(0.30, 0.20, 0.004),
           thickness=0.004):
    return ElementSpec(
        "plate", kind, "hardwood", dims,
        thickness_m=thickness,
        ports=ports or (PortSpec("center", "point"),),
        max_modes=1,
    )


def test_split_port_ref_accepts_element_and_port():
    assert split_port_ref("lid.area") == ("lid", "area")


@pytest.mark.parametrize("ref", ["lid", ".area", "lid.", ""])
def test_split_port_ref_rejects_incomplete_references(ref):
    with pytest.raises(AssemblySpecError):
        split_port_ref(ref)


def test_port_index_names_every_element_port():
    spec = AssemblySpec((_plate(),), ())
    assert port_index(spec) == {"plate.center": "point"}


def test_an_assembly_needs_an_element():
    with pytest.raises(AssemblySpecError):
        AssemblySpec((), ())


def test_element_ids_are_unique():
    with pytest.raises(AssemblySpecError):
        AssemblySpec((_plate(), _plate()), ())


def test_unknown_element_kind_is_rejected():
    with pytest.raises(AssemblySpecError):
        AssemblySpec((_plate(kind="membrane"),), ())


def test_dims_must_be_three_positive_lengths():
    with pytest.raises(AssemblySpecError):
        AssemblySpec((_plate(dims=(0.3, 0.2, -1.0)),), ())


def test_a_plate_needs_a_thickness():
    with pytest.raises(AssemblySpecError):
        AssemblySpec((_plate(thickness=None),), ())


def test_duplicate_port_ids_are_rejected():
    ports = (PortSpec("center", "point"), PortSpec("center", "point"))
    with pytest.raises(AssemblySpecError):
        AssemblySpec((_plate(ports=ports),), ())


def test_a_ring_port_needs_a_radius():
    ports = (PortSpec("edge", "ring", samples=8),)
    with pytest.raises(AssemblySpecError):
        AssemblySpec((_plate(ports=ports),), ())


def test_an_element_rejects_port_kinds_it_cannot_own():
    ports = (PortSpec("volume", "volume"),)
    with pytest.raises(AssemblySpecError):
        AssemblySpec((_plate(ports=ports),), ())


def test_junction_ports_must_exist():
    junction = JunctionSpec("j", "glue", ("plate.center", "plate.missing"))
    with pytest.raises(AssemblySpecError):
        AssemblySpec((_plate(),), (junction,))


def test_ground_takes_exactly_one_port():
    junction = JunctionSpec("j", "ground", ("plate.center", "plate.center"))
    with pytest.raises(AssemblySpecError):
        AssemblySpec((_plate(),), (junction,))


def test_a_spring_needs_stiffness_or_damping():
    ports = (PortSpec("a", "point"), PortSpec("b", "point"))
    junction = JunctionSpec("j", "spring", ("plate.a", "plate.b"))
    with pytest.raises(AssemblySpecError):
        AssemblySpec((_plate(ports=ports),), (junction,))


def test_fluid_needs_a_volume():
    ports = (PortSpec("a", "area"), PortSpec("b", "area"))
    junction = JunctionSpec("j", "fluid", ("plate.a", "plate.b"))
    with pytest.raises(AssemblySpecError):
        AssemblySpec((_plate(ports=ports),), (junction,))


def test_fluid_ports_must_be_area_or_volume():
    ports = (PortSpec("a", "point"), PortSpec("b", "point"))
    junction = JunctionSpec("j", "fluid", ("plate.a", "plate.b"),
                            volume_m3=0.01)
    with pytest.raises(AssemblySpecError):
        AssemblySpec((_plate(ports=ports),), (junction,))


def test_contact_ports_must_exist():
    with pytest.raises(AssemblySpecError):
        AssemblySpec((_plate(),), (), contact_ports=("plate.missing",))


def test_a_valid_spec_keeps_its_contact_ports():
    spec = AssemblySpec((_plate(),), (), contact_ports=("plate.center",))
    assert spec.contact_ports == ("plate.center",)
