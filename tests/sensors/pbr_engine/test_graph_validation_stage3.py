"""Focused stage-three element, port and junction validation regressions."""
from __future__ import annotations

import pytest

from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    AssemblySpecError,
    ElementSpec,
    JunctionSpec,
    PortSpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    validate_junctions,
)


def _plate(port=None, **changes):
    values = {
        "id": "plate", "kind": "plate", "material": "hardwood",
        "dims_m": (0.30, 0.20, 0.004), "thickness_m": 0.004,
        "ports": (port or PortSpec("center", "point"),),
    }
    values.update(changes)
    return ElementSpec(**values)


def _line_port(**changes):
    values = {
        "id": "edge", "kind": "line", "direction": (0.0, 1.0, 0.0),
        "length_m": 0.20,
    }
    values.update(changes)
    return PortSpec(**values)


def _frame3d(port=None, **changes):
    values = {
        "id": "frame", "kind": "frame3d", "material": "steel",
        "dims_m": (1.0, 1.0, 1.0), "section_dims_m": (0.05, 0.10),
        "ports": (port or PortSpec("center", "point"),),
    }
    values.update(changes)
    return ElementSpec(**values)


@pytest.mark.parametrize("normal", [
    (0.0, 0.0, 0.0), (0.0, 0.0, 2.0),
])
def test_port_normal_must_be_nonzero_unit(normal):
    with pytest.raises(AssemblySpecError, match="unit"):
        AssemblySpec((_plate(PortSpec("center", "point", normal=normal)),),
                     ())


def test_a_negative_unit_normal_is_valid():
    port = PortSpec("center", "point", normal=(0.0, 0.0, -1.0))
    assert AssemblySpec((_plate(port),), ()).elements[0].ports == (port,)


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
def test_optional_port_line_stiffness_is_positive_finite(value):
    port = _line_port(line_stiffness_n_m2=value)
    with pytest.raises(AssemblySpecError, match="positive and finite"):
        AssemblySpec((_plate(port),), ())


def test_positive_port_line_stiffness_is_valid():
    port = _line_port(line_stiffness_n_m2=1.0e6)
    assert AssemblySpec((_plate(port),), ()).elements[0].ports == (port,)


def test_port_line_stiffness_needs_a_line_port():
    port = PortSpec("center", "point", line_stiffness_n_m2=1.0)
    with pytest.raises(AssemblySpecError, match="needs a line port"):
        AssemblySpec((_plate(port),), ())


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
def test_optional_junction_line_stiffness_is_positive_finite(value):
    junction = JunctionSpec(
        "bearing", "line_support", ("plate.edge",),
        line_stiffness_n_m2=value,
    )
    with pytest.raises(AssemblySpecError, match="positive"):
        validate_junctions.validate_junction(junction, {"plate.edge": "line"})


def test_line_damping_alone_keeps_the_legacy_valid_case():
    junction = JunctionSpec(
        "bearing", "line_support", ("plate.edge",),
        line_damping_ns_m2=1.0,
    )
    validate_junctions.validate_junction(junction, {"plate.edge": "line"})


@pytest.mark.parametrize("kind,field,value,ports", [
    ("glue", "stiffness_n_m", 0.0, ("p.a", "p.b")),
    ("glue", "damping_ns_m", 0.0, ("p.a", "Fixed.b")),
    ("spring", "volume_m3", 0.0, ("p.a", "p.b")),
    ("fluid", "stiffness_n_m", 0.0, ("p.a", "p.b")),
    ("support", "volume_m3", 0.0, ("p.a",)),
    ("line_support", "stiffness_n_m", 0.0, ("p.a",)),
    ("contact", "inertance_kg_m4", 0.0, ("p.a", "p.b")),
    ("ring_contact", "signs", (1.0, 1.0), ("p.a", "p.b")),
])
def test_junctions_reject_fields_owned_by_another_kind(
        kind, field, value, ports):
    junction = JunctionSpec("j", kind, ports, **{field: value})
    refs = {"p.a": "point", "p.b": "point"}
    with pytest.raises(AssemblySpecError, match="does not take"):
        validate_junctions.validate_junction(junction, refs)


@pytest.mark.parametrize("kinds", [
    ("ring", "area"), ("line", "volume"), ("point", "area"),
])
def test_fluid_accepts_only_area_and_volume_ports(kinds):
    junction = JunctionSpec(
        "fluid", "fluid", ("p.a", "p.b"), volume_m3=0.01,
    )
    refs = {"p.a": kinds[0], "p.b": kinds[1]}
    with pytest.raises(AssemblySpecError, match="area or volume"):
        validate_junctions.validate_junction(junction, refs)


def test_sphere_dimensions_must_be_equal():
    element = ElementSpec(
        "sphere", "solid", "hardwood", (0.08, 0.08, 0.09),
        solid_basis="sphere",
    )
    with pytest.raises(AssemblySpecError, match="equal"):
        AssemblySpec((element,), ())


def test_equal_sphere_dimensions_remain_valid():
    element = ElementSpec(
        "sphere", "solid", "hardwood", (0.08, 0.08, 0.08),
        solid_basis="sphere",
    )
    assert AssemblySpec((element,), ()).elements == (element,)


@pytest.mark.parametrize("dims", [None, (0.05,), (0.05, 0.0),
                                  (0.05, float("nan"))])
def test_frame3d_section_dimensions_are_required_and_positive(dims):
    with pytest.raises(AssemblySpecError, match="section_dims_m"):
        AssemblySpec((_frame3d(section_dims_m=dims),), ())


def test_section_dimensions_belong_only_to_frame3d():
    with pytest.raises(AssemblySpecError, match="only a frame3d"):
        AssemblySpec((_plate(section_dims_m=(0.05, 0.10)),), ())


def test_elastic_frame_flag_belongs_only_to_frame3d():
    with pytest.raises(AssemblySpecError, match="only a frame3d"):
        AssemblySpec((_plate(elastic_frame=True),), ())
    assert AssemblySpec((_frame3d(elastic_frame=True),), ())


@pytest.mark.parametrize("owner", [_plate, _frame3d])
def test_frame_line_reuses_line_geometry_and_minimum_samples(owner):
    port = _line_port(kind="frame_line", samples=4)
    assert AssemblySpec((owner(port),), ()).elements[0].ports == (port,)
    with pytest.raises(AssemblySpecError, match="at least 4 samples"):
        AssemblySpec((owner(_line_port(kind="frame_line", samples=3)),), ())


def test_duplicate_contact_port_references_are_rejected():
    with pytest.raises(AssemblySpecError, match="unique"):
        AssemblySpec((_plate(),), (),
                     contact_ports=("plate.center", "plate.center"))


def test_a_contact_cannot_reference_the_same_port_twice():
    junction = JunctionSpec(
        "touch", "contact", ("plate.center", "plate.center"),
        stiffness_n_m=1.0,
    )
    with pytest.raises(AssemblySpecError, match="same port twice"):
        AssemblySpec((_plate(),), (junction,))


def test_a_contact_rejects_incompatible_port_kinds():
    ports = (PortSpec("center", "point"), _line_port())
    junction = JunctionSpec(
        "touch", "contact", ("plate.center", "plate.edge"),
        stiffness_n_m=1.0,
    )
    with pytest.raises(AssemblySpecError, match="point or area"):
        AssemblySpec((_plate(ports=ports),), (junction,))


def test_a_contact_between_distinct_ports_of_one_element_is_valid():
    ports = (PortSpec("a", "point"), PortSpec("b", "area"))
    junction = JunctionSpec(
        "touch", "contact", ("plate.a", "plate.b"), stiffness_n_m=1.0,
    )
    assert AssemblySpec((_plate(ports=ports),), (junction,)).junctions == (
        junction,
    )


def test_a_self_glue_between_distinct_ports_remains_valid():
    ports = (PortSpec("a", "point"), PortSpec("b", "point"))
    junction = JunctionSpec("weld", "glue", ("plate.a", "plate.b"))
    assert AssemblySpec((_plate(ports=ports),), (junction,)).junctions == (
        junction,
    )
