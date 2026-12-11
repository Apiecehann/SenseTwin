"""Group poses derive external coordinates while local modes stay fixed."""
from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.contact_record import (
    ContactRecord,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    AssemblySpecError,
    PortSpec,
    compile_assembly,
    flat_plate_scene,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.contact_patch import (
    boundary_names,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.elements import (
    build_component,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.pose import (
    face_group_normal,
    face_group_position,
    face_group_receiver,
    port_group_direction,
    port_group_normal,
    port_group_position,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.port_signal import (
    contact_row,
)
from sensetwin.sensors.audio.pbr_engine.physics.group import (
    ObjectPose,
    namespaced,
)


def _pose():
    return ObjectPose(
        position=(0.4, -0.2, 0.1),
        rotation=((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
    )


def _scene(receiver=None):
    scene = flat_plate_scene(points=((0.1, 0.05, 0.0),))
    element = replace(
        scene.elements[0], face_position=(0.02, 0.03, 0.01),
        face_receiver=receiver,
    )
    return replace(scene, elements=(element,))


def _component(spec):
    element = spec.elements[0]
    named = boundary_names(spec).get(element.id, frozenset())
    return build_component(element, named)


def test_pose_keeps_compiled_modes_labels_port_maps_and_pickups_bitwise():
    scene = _scene()
    plain = compile_assembly(namespaced("cup", scene))
    posed = compile_assembly(namespaced("cup", scene, _pose()))
    np.testing.assert_array_equal(
        plain.bank.frequency_hz, posed.bank.frequency_hz)
    assert plain.bank.labels == posed.bank.labels
    np.testing.assert_array_equal(
        plain.bank.per_event_pickup_gains, posed.bank.per_event_pickup_gains)
    first = _component(plain.spec)
    second = _component(posed.spec)
    assert first.labels == second.labels
    np.testing.assert_array_equal(first.M, second.M)
    np.testing.assert_array_equal(first.K, second.K)
    assert first.port_maps.keys() == second.port_maps.keys()
    for name in first.port_maps:
        np.testing.assert_array_equal(
            first.port_maps[name], second.port_maps[name])


def test_face_pose_changes_radiation_but_not_the_group_frame_receiver():
    receiver = (0.30, 0.20, math.sqrt(0.87))
    scene = _scene(receiver)
    plain = compile_assembly(namespaced("cup", scene))
    posed = compile_assembly(namespaced("cup", scene, _pose()))
    assert not np.array_equal(
        plain.bank.radiation_gain, posed.bank.radiation_gain)
    element = posed.spec.elements[0]
    assert face_group_receiver(element) == receiver
    assert element.group_face_receiver == receiver
    assert face_group_position(element) == pytest.approx((0.42, -0.21, 0.13))
    assert face_group_normal(element) == pytest.approx((0.0, -1.0, 0.0))


def test_port_signal_uses_the_group_normal():
    scene = flat_plate_scene()
    compiled = compile_assembly(namespaced("cup", scene, _pose()))
    ref = "cup.plate.p0"
    record = ContactRecord(
        time_s=0.0, port_b=ref, normal=(0.0, -1.0, 0.0))
    assert contact_row(compiled, record) == (compiled.port_rows[ref], -1.0)


def test_pose_accessors_fall_back_to_local_coordinates():
    port = PortSpec("p", "point", position=(1.0, 2.0, 3.0))
    assert port_group_position(port) == port.position
    assert port_group_normal(port) == port.normal
    assert port_group_direction(port) == port.direction
    element = _scene().elements[0]
    assert face_group_position(element) == element.face_position
    assert face_group_normal(element) == element.face_normal
    assert face_group_receiver(element) is None


@pytest.mark.parametrize("changes", [
    {"group_position": (float("nan"), 0.0, 0.0)},
    {"group_normal": (0.0, 0.0, 2.0)},
    {"group_direction": (0.0, 0.0, 0.0)},
])
def test_invalid_derived_port_coordinates_are_rejected(changes):
    scene = flat_plate_scene()
    port = replace(scene.elements[0].ports[0], **changes)
    element = replace(scene.elements[0], ports=(port,))
    with pytest.raises(AssemblySpecError):
        AssemblySpec((element,), (), contact_ports=scene.contact_ports)


@pytest.mark.parametrize("changes", [
    {"group_face_position": (float("inf"), 0.0, 0.0)},
    {"group_face_normal": (0.0, 0.0, 2.0)},
    {"group_face_receiver": (0.0, float("nan"), 1.0)},
])
def test_invalid_derived_face_coordinates_are_rejected(changes):
    scene = flat_plate_scene()
    element = replace(scene.elements[0], **changes)
    with pytest.raises(AssemblySpecError):
        AssemblySpec((element,), (), contact_ports=scene.contact_ports)
