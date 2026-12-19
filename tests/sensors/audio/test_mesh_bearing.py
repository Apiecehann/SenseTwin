"""Bind the active subset of a mesh rim to an automatic group member."""

import numpy as np
import pytest

from sensetwin.sensors.audio.automatic_contact_matching import (
    _match_limits, _nearest_match,
)
from sensetwin.sensors.audio.automatic_contact_model import (
    AutomaticContactPolicy,
)
from sensetwin.sensors.audio.automatic_contact_ports import (
    authored_ports, prepare_bearing_member,
)
from sensetwin.sensors.audio.pbr_engine.core.point_binding import (
    Binding, BoundPoint, Column, Step,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.spec import (
    AssemblySpec, ElementSpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.support_topology import (
    mesh_candidates,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.traction import (
    channel_frame, rigid_traction_columns,
)
from sensetwin.sensors.audio.pbr_engine.physics.group.model import (
    GroupObject, ObjectPose,
)


def _column(name, values):
    return Column(name, values.dtype.str, values.shape, values.tobytes())


def _binding(points, loads, sign):
    normals = np.tile([0., 0., -sign], (len(points), 1))
    shapes = (0, 1) if sign == 1 else (1, 0)
    rows = tuple(BoundPoint(i, 0, shapes, shapes, (0.,) * 4, None, "ignored")
                 for i in range(len(points)))
    step = Step(0, 0., .01, rows)
    columns = (_column("point_world_m", points),
               _column("normal_a_to_b", normals),
               _column("force_on_body0_world_n", -normals * loads[:, None]))
    return Binding(0, 0, columns, (step,), ())


def _prepare(angle, loads, sign):
    theta = np.arange(8) * np.pi / 4
    rim = np.c_[np.cos(theta), np.sin(theta), np.zeros(8)]
    faces = [(i, (i + 1) % 8, 8) for i in range(8)]
    candidates = mesh_candidates(np.vstack((rim, (0, 0, 1))), faces)
    c, s = np.cos(angle), np.sin(angle)
    pose = ObjectPose((0., 0., s), ((c, 0, s), (0, 1, 0), (-s, 0, c)))
    points = np.array([pose.apply(p) for p in rim])
    plate = ElementSpec("p", "plate", "hardwood", (2., 2., .01),
                        thickness_m=.01)
    member = GroupObject("cup", AssemblySpec((plate,), ()), 1., pose)
    binding = _binding(points, loads, sign)
    policy = AutomaticContactPolicy()
    return prepare_bearing_member(member, "p", candidates, binding, policy,
                                  world=0, shape=0, step=0)


@pytest.mark.parametrize("sign", [-1, 1])
def test_loaded_tilted_and_detached(sign):
    policy = AutomaticContactPolicy()
    full = _prepare(0, np.ones(8), sign)
    placed = authored_ports((full,), policy)
    assert len(placed) == 8
    matched, _ = _nearest_match(placed, (), (0, 1, 0), (0, 0, sign),
                                _match_limits(policy), "support")
    assert matched.name == "cup.p.bearing_2"
    partial = _prepare(.1, np.eye(8)[0], sign)
    port, = authored_ports((partial,), policy)
    assert port.position == pytest.approx((np.cos(.1), 0, 0))
    detached = _prepare(.1, np.zeros(8), sign)
    assert not authored_ports((detached,), policy)


def test_measured_wrench_and_power_reach_rigid_map_once():
    loads = np.arange(1., 9.)
    member = _prepare(0, loads, 1)
    ports = member.spec.elements[0].ports
    generalized = np.zeros(6)
    velocity = np.arange(1., 7.)
    power = 0.
    for port, load in zip(ports, loads, strict=True):
        matrix = rigid_traction_columns(port, (2., 2.), 1., (1., 1.), 1.)
        frame = channel_frame(port.normal, port.direction)
        traction = frame.T @ [0., 0., load]
        generalized += matrix @ traction
        power += traction @ (matrix.T @ velocity)
    theta = np.arange(8) * np.pi / 4
    expected = [loads.sum(), -np.cos(theta) @ loads,
                -np.sin(theta) @ loads, 0., 0., 0.]
    assert generalized == pytest.approx(expected)
    assert power == pytest.approx(velocity @ expected)
