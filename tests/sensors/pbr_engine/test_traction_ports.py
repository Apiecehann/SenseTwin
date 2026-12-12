"""Physical vector traction, reciprocity, reaction routing and opt-in graphs."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import group_cases as cases
from sensetwin.sensors.audio.pbr_engine.core.contact_record import ContactRecord
from sensetwin.sensors.audio.pbr_engine.physics.graph.cache import (
    compile_assembly,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.model import (
    ComponentModel,
    VectorPortMap,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.spec import (
    AssemblySpec,
    AssemblySpecError,
    ElementSpec,
    JunctionSpec,
    PortSpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.traction import (
    TractionError,
    assembly_traction_map,
    modal_traction_map,
    rigid_tangent_columns,
    rigid_traction_columns,
    rotate_traction_map,
    traction_channels,
    traction_modal_drive,
)
from sensetwin.sensors.audio.pbr_engine.physics.group import compile_group_plan
from sensetwin.sensors.audio.pbr_engine.physics.group.traction_routing import (
    route_traction_pair,
    route_traction_record,
)

def _component(name, normal, tangent_x, tangent_y):
    normal = np.asarray(normal, dtype=float)
    columns = np.column_stack((normal, tangent_x, tangent_y))
    mapping = VectorPortMap(columns, np.eye(3))
    return ComponentModel(
        element_id=name, kind="solid", M=np.eye(2), K=np.diag([4.0, 9.0]),
        damping_eta=np.full(2, 1.0e-4), port_maps={name: normal[:, None]},
        radiation_resistance=np.zeros(2), labels=("a", "b"), material=None,
        total_mass_kg=1.0, vector_port_maps={name: mapping},
    )


def _parts():
    first = _component("a", [1.0, 0.0], [0.0, 1.0], [0.5, 0.0])
    second = _component("b", [0.0, 1.0], [1.0, 0.0], [0.0, 0.5])
    return first, second


def test_modal_projection_uses_assembled_vectors_and_is_reciprocal():
    first, second = _parts()
    matrix = np.array([[1.0, 0.2, 0.0], [0.0, 1.0, 0.3],
                       [0.3, 0.0, 1.0], [0.1, 0.4, 1.0]])
    vectors = np.linalg.qr(matrix)[0]
    a = modal_traction_map(first, vectors, "a", offset=0)
    b = modal_traction_map(second, vectors, "b", offset=2)
    np.testing.assert_allclose(a, vectors[:2].T @ first.vector_port_maps[
        "a"].columns)
    cross = a @ b.T
    force_a, force_b = np.array([1.0, 2.0, -1.0]), np.array([-0.5, 1.0, 3.0])
    assert force_a @ cross @ force_b == pytest.approx(
        force_b @ cross.T @ force_a)


def test_static_identity_preserves_generalized_force_and_port_pickup():
    first, _ = _parts()
    mapping = modal_traction_map(first, np.eye(2), "a")
    force = np.array([2.0, -3.0, 4.0])
    coordinates = np.array([0.5, -0.25])
    np.testing.assert_allclose(mapping, first.vector_port_maps["a"].columns)
    np.testing.assert_allclose(traction_modal_drive(mapping, force),
                               first.vector_port_maps["a"].columns @ force)
    pickup = mapping.T @ coordinates
    np.testing.assert_allclose(pickup,
                               first.vector_port_maps["a"].columns.T
                               @ coordinates)
    assert force @ pickup == pytest.approx(
        traction_modal_drive(mapping, force) @ coordinates)


def test_missing_or_invalid_tangential_channels_are_rejected():
    first, _ = _parts()
    with pytest.raises(TractionError, match="no tangential"):
        assembly_traction_map(type("C", (), {"port_vectors": {}})(), "a.p")
    with pytest.raises(TractionError, match="explicit 3D frame"):
        traction_channels(first, "a", [[0.0], [1.0]], [[1.0], [0.0]])
    with pytest.raises(ValueError, match="tangential DOFs"):
        VectorPortMap(np.column_stack(([1.0, 0.0], [0.0, 0.0],
                                       [1.0, 0.0])), np.eye(3))
    with pytest.raises(ValueError, match="orthonormal"):
        VectorPortMap(np.ones((2, 3)), np.ones((3, 3)))
    port = PortSpec("p", "point", position=(0.0, 0.0, 0.1),
                    normal=(1.0, 0.0, 1.0), direction=(0.0, 1.0, 0.0))
    with pytest.raises(TractionError, match="axis-aligned"):
        rigid_tangent_columns(port, (1.0, 1.0, 0.1), (1.0, 1.0))


def test_rotation_preserves_virtual_work_in_the_contact_frame():
    first, _ = _parts()
    mapping = modal_traction_map(first, np.eye(2), "a")
    angle = 0.37
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0.0],
                         [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])
    rotated = rotate_traction_map(mapping, rotation)
    force = np.array([1.0, -2.0, 0.5])
    np.testing.assert_allclose(
        traction_modal_drive(rotated, force),
        traction_modal_drive(mapping, rotation.T @ force))


def test_pair_routing_returns_opposite_signed_modal_rows():
    a = np.arange(12.0).reshape(4, 3)
    b = np.arange(12.0).reshape(4, 3) + 1.0
    force = np.array([1.0, 2.0, -1.0])
    same, = route_traction_pair("g", a, "g", b)
    assert same.signs == (-1.0, 1.0)
    np.testing.assert_allclose(same.modal_drive(force), b @ force - a @ force)
    left, right = route_traction_pair("left", a, "right", b)
    assert left.signs == (-1.0,) and right.signs == (1.0,)
    np.testing.assert_allclose(left.modal_drive(force), -a @ force)
    np.testing.assert_allclose(right.modal_drive(force), b @ force)


def _vector_scene():
    plate = ElementSpec(
        "body.plate", "plate", "hardwood", (0.3, 0.2, 0.02),
        boundary="free", thickness_m=0.02, rigid_body=True,
        vector_traction=True, max_modes=4,
        ports=(PortSpec("p", "point", position=(0.0, 0.0, 0.01),
                        radius_m=0.01),
               PortSpec("mount", "point", position=(0.0, 0.0, -0.01),
                        normal=(0.0, 0.0, -1.0), radius_m=0.01)),
    )
    block = ElementSpec(
        "body.block", "solid", "hardwood", (0.02, 0.02, 0.02),
        rigid_body=True, vector_traction=True, max_modes=2,
        ports=(PortSpec("p", "point", position=(0.0, 0.0, -0.01),
                        normal=(0.0, 0.0, -1.0), radius_m=0.01),),
    )
    contact = JunctionSpec(
        "contact", "contact", ("body.plate.p", "body.block.p"),
        stiffness_n_m=1.0e5, damping_ns_m=10.0,
        tangential_stiffness_n_m=1.0e4, tangential_damping_ns_m=2.0,
    )
    return AssemblySpec(
        (plate, block),
        (JunctionSpec("ground", "ground", ("body.plate.mount",)), contact),
        contact_ports=("body.plate.p", "body.block.p"),
    )


def test_opted_in_plate_and_block_conduct_tangential_force_and_slip():
    spec = _vector_scene()
    compiled = compile_assembly(spec)
    record = ContactRecord(0.0, port_a="body.plate.p",
                           port_b="body.block.p", normal=(0.0, 0.0, -1.0))
    route, = route_traction_record(record, {"body": "group"},
                                   {"group": compiled}, event=7)
    assert route.event == 7
    force = np.array([0.0, 1.0, 0.0])
    plate_drive = traction_modal_drive(
        assembly_traction_map(compiled, "body.plate.p"), force)
    drive = route.modal_drive(force)
    active = np.abs(drive) > 1.0e-10
    assert np.any(np.abs(plate_drive) > 1.0e-10)
    assert np.any(active)
    assert any("tilt" in label for label in np.asarray(compiled.bank.labels)[
        active])
    normal = traction_modal_drive(
        assembly_traction_map(compiled, "body.plate.p"), (1.0, 0.0, 0.0))
    assert np.any(active & (np.abs(normal) < 1.0e-10))
    np.testing.assert_allclose(route.modal_drive(-force), -drive)


def test_production_vector_projection_is_reciprocal():
    compiled = compile_assembly(_vector_scene())
    a = assembly_traction_map(compiled, "body.plate.p")
    b = assembly_traction_map(compiled, "body.block.p")
    into_a = compiled.port_vector_frames["body.block.p"].T @ (
        compiled.port_vector_frames["body.plate.p"])
    b = b @ into_a
    omega2 = (2.0 * np.pi * compiled.bank.frequency_hz) ** 2
    cross = a.T @ (b / omega2[:, None])
    reverse = b.T @ (a / omega2[:, None])
    np.testing.assert_allclose(cross, reverse.T, rtol=1.0e-12, atol=1.0e-12)
    force_a = np.array([0.0, 1.0, 0.5])
    force_b = np.array([-1.0, 0.25, 0.0])
    assert force_a @ cross @ force_b == pytest.approx(
        force_b @ reverse @ force_a, rel=1.0e-12)


def test_side_face_block_pair_is_reciprocal_and_routes_twist():
    port = PortSpec("side", "point", position=(0.1, 0.2, 0.3),
                    normal=(1.0, 0.0, 0.0), direction=(0.0, 1.0, 0.0))
    columns = rigid_traction_columns(
        port, (1.0, 2.0, 3.0), 2.0, (1.0, 1.0), 0.5)
    assert columns[3, 0] == pytest.approx(1.0 / np.sqrt(2.0))
    assert columns[4, 1] == pytest.approx(1.0 / np.sqrt(2.0))
    assert columns[5, 1] == pytest.approx(0.1 / np.sqrt(0.5))
    assert columns[1, 0] == pytest.approx(0.6)

    def block(name, side):
        port = PortSpec("p", "point", position=(0.05 * side, 0.0, 0.0),
                        normal=(float(side), 0.0, 0.0),
                        direction=(0.0, 1.0, 0.0), radius_m=0.01)
        return ElementSpec(
            name, "solid", "hardwood", (0.1, 0.1, 0.1), rigid_body=True,
            vector_traction=True, max_modes=1, ports=(port,))

    spec = AssemblySpec(
        (block("a.block", 1), block("b.block", -1)),
        (JunctionSpec(
            "c", "contact", ("a.block.p", "b.block.p"),
            stiffness_n_m=1.0e5, damping_ns_m=10.0,
            tangential_stiffness_n_m=1.0e4, tangential_damping_ns_m=2.0),),
        contact_ports=("a.block.p", "b.block.p"),
    )
    compiled = compile_assembly(spec)
    record = ContactRecord(0.0, port_a="a.block.p", port_b="b.block.p",
                           normal=(1.0, 0.0, 0.0))
    route, = route_traction_record(
        record, {"a": "g", "b": "g"}, {"g": compiled})
    drive = route.modal_drive((0.0, 1.0, 0.0))
    active = np.abs(drive) > 1.0e-10
    assert np.any(active)
    assert any("twist" in label for label in np.asarray(compiled.bank.labels)[
        active])
    a = assembly_traction_map(compiled, "a.block.p")
    b = assembly_traction_map(compiled, "b.block.p")
    b = b @ compiled.port_vector_frames["b.block.p"].T @ (
        compiled.port_vector_frames["a.block.p"])
    omega2 = (2.0 * np.pi * compiled.bank.frequency_hz) ** 2
    np.testing.assert_allclose(a.T @ (b / omega2[:, None]),
                               (b.T @ (a / omega2[:, None])).T,
                               rtol=1.0e-12, atol=1.0e-12)


def test_legacy_normal_only_graph_rejects_tangential_traction():
    spec = _vector_scene()
    elements = tuple(replace(element, vector_traction=False)
                     for element in spec.elements)
    junctions = tuple(replace(junction, tangential_stiffness_n_m=0.0,
                              tangential_damping_ns_m=0.0)
                      for junction in spec.junctions)
    legacy = AssemblySpec(elements, junctions, spec.contact_ports)
    compiled = compile_assembly(legacy)
    assert compiled.port_vectors == {}
    with pytest.raises(TractionError, match="no tangential"):
        assembly_traction_map(compiled, "body.plate.p")


def test_group_tangential_mapping_retains_in_plane_modes():
    plate, block = _vector_scene().elements
    plate = replace(plate, id="plate")
    block = replace(block, id="block")
    plate_scene = AssemblySpec(
        (plate,), (), contact_ports=("plate.p",),
        support_ports=("plate.p", "plate.mount"))
    block_scene = AssemblySpec(
        (block,), (), contact_ports=("block.p",),
        support_ports=("block.p",))
    objects = (cases.member("bench", plate_scene),
               cases.member("A", block_scene, position=(0.0, 0.0, 0.02)))
    hold = cases.hold("bench.plate.p", "A.block.p", normal=(0.0, 0.0, -1.0))
    preload = cases.preload(hold, 1.0, position=(0.0, 0.0, 0.01))
    pair = ("bench.plate.p", "A.block.p")
    plan = compile_group_plan(
        objects, (hold,), preloads=(preload,),
        tangential_contact={pair: (1.0e4, 2.0)})
    plain = compile_group_plan(objects, (hold,), preloads=(preload,))
    contact = plan.groups[0].group.contacts[0]
    assert contact.tangential_stiffness_n_m == 1.0e4
    assert (plan.groups[0].compiled.bank.frequency_hz.size
            > plain.groups[0].compiled.bank.frequency_hz.size)


def test_vector_opt_in_and_dissipative_tangent_are_explicit():
    element = _vector_scene().elements[0]
    with pytest.raises(AssemblySpecError, match="rigid plate or block"):
        AssemblySpec((ElementSpec(
            "p", "plate", "hardwood", (0.3, 0.2, 0.02), thickness_m=0.02,
            vector_traction=True),), ())
    junction = JunctionSpec(
        "c", "contact", ("body.plate.p", "body.block.p"),
        stiffness_n_m=1.0, tangential_stiffness_n_m=1.0,
    )
    with pytest.raises(AssemblySpecError, match="stiffness and damping"):
        AssemblySpec(_vector_scene().elements, (junction,))
    assert element.vector_traction is True
