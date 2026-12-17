"""Self-consistent eccentric A-on-B and two-grip spatial action fixture."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import (
    STANDARD_GRAVITY, SR,
)
from sensetwin.sensors.audio.pbr_engine.core.contact_force import (
    MeasuredContactPreload, MeasuredSupportPreload,
)
from sensetwin.sensors.audio.pbr_engine.core.contact_record import (
    ContactRecord, LoadInterval,
)
from sensetwin.sensors.audio.pbr_engine.core.microphone import (
    MicrophoneFrame, MicrophonePose, MicrophoneSpec,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation, DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec, ElementSpec, PortSpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.group import (
    ExternalSupportRecord, GroupObject, GroupObjectFrame, ObjectPose,
    compile_group_timeline,
)

DURATION_S = 0.20
A_MASS_KG = B_MASS_KG = 0.20
A_DIMS_M = (0.08, 0.08, 0.04)
B_DIMS_M = (0.10, 0.08, 0.04)
A_ON_B_Z_M = 2*A_DIMS_M[2]/2
LIFT_M = 0.06
ECCENTRIC_M = 0.01
CONTACT_HALF_SPAN_M = 0.02
GRIP_X_M = B_DIMS_M[0]/2
GRIP_NORMAL_N = 10.0
GRIP_MU = 0.3
EVENT_TIMES_S = (0.02, 0.06, 0.12, 0.18)
ENERGY_J = 1.0e-6
RADIUS_M = 0.01
WINDOW_S = 0.001
TOTAL_WEIGHT_N = (A_MASS_KG+B_MASS_KG)*STANDARD_GRAVITY
A_WEIGHT_MOMENT_NM = ECCENTRIC_M*A_MASS_KG*STANDARD_GRAVITY


@dataclass(frozen=True)
class Scenario:
    observation: CausalSceneObservation
    timeline: object
    ports: tuple
    positions: tuple


def _block_scene(name):
    if name == "A":
        dims = A_DIMS_M
        ports = (
            PortSpec("bottom_left", "point", (-CONTACT_HALF_SPAN_M, 0, -0.02),
                     normal=(0, 0, -1), radius_m=RADIUS_M),
            PortSpec("bottom_right", "point", (CONTACT_HALF_SPAN_M, 0, -0.02),
                     normal=(0, 0, -1), radius_m=RADIUS_M),
            PortSpec("side_strike", "point", (0.04, 0, -0.02),
                     normal=(1, 0, 0), radius_m=RADIUS_M),
        )
    else:
        dims = B_DIMS_M
        ports = (
            PortSpec("top_left", "point", (-0.01, 0, 0.02),
                     normal=(0, 0, 1), radius_m=RADIUS_M),
            PortSpec("top_right", "point", (0.03, 0, 0.02),
                     normal=(0, 0, 1), radius_m=RADIUS_M),
            PortSpec("side_strike", "point", (GRIP_X_M, 0, 0.02),
                     normal=(1, 0, 0), radius_m=RADIUS_M),
            PortSpec("bottom", "point", (0, 0, -0.02),
                     normal=(0, 0, -1), radius_m=RADIUS_M),
            PortSpec("grip_left", "point", (-GRIP_X_M, 0, 0),
                     normal=(-1, 0, 0), radius_m=RADIUS_M),
            PortSpec("grip_right", "point", (GRIP_X_M, 0, 0),
                     normal=(1, 0, 0), radius_m=RADIUS_M),
        )
    element = ElementSpec(
        "block", "solid", "hardwood", dims, boundary="free",
        ports=ports, max_modes=6,
    )
    refs = tuple(f"block.{port.id}" for port in ports)
    return AssemblySpec(
        (element,), (), contact_ports=refs, support_ports=refs,
    )


def _member(name, z_m):
    mass = A_MASS_KG if name == "A" else B_MASS_KG
    x_m = ECCENTRIC_M if name == "A" else 0.0
    return GroupObject(
        name, _block_scene(name), mass,
        pose=ObjectPose(position=(x_m, 0.0, z_m)),
    )


def _objects_at(index):
    z_b = LIFT_M if index == 2 else 0.0
    return (_member("A", z_b+A_ON_B_Z_M), _member("B", z_b))


def _strike(index, port_a, port_b):
    time_s = EVENT_TIMES_S[index]
    normal = (-1.0, 0.0, 0.0) if "side" in port_b else (0.0, 0.0, -1.0)
    contact = ContactRecord(
        time_s=time_s, port_a=port_a, port_b=port_b, normal=normal,
    )
    return DiscreteStrikeEvent(
        time_s, ENERGY_J, v_impact_m_s=0.25, contact=contact,
    )


def _events():
    return (
        _strike(0, "B.block.top_right", "A.block.bottom_right"),
        _strike(1, "A.block.side_strike", "B.block.side_strike"),
        _strike(2, "B.block.side_strike", "A.block.side_strike"),
        _strike(3, "B.block.top_right", "A.block.bottom_right"),
    )


def _authored_ports():
    return (
        ("B.block.top_right", "A.block.bottom_right"),
        ("A.block.side_strike", "B.block.side_strike"),
        ("B.block.side_strike", "A.block.side_strike"),
        ("B.block.top_right", "A.block.bottom_right"),
    )


def _port_position(objects, ref):
    name, element_id, port_id = ref.split(".")
    member = next(item for item in objects if item.id == name)
    element = next(item for item in member.spec.elements
                   if item.id == element_id)
    port = next(item for item in element.ports if item.id == port_id)
    return member.pose.apply(port.position)


def _authored_positions():
    rows = []
    for index, (port_a, port_b) in enumerate(_authored_ports()):
        objects = _objects_at(index)
        rows.append((_port_position(objects, port_a),
                     _port_position(objects, port_b)))
    return tuple(rows)


def expected_contact_loads():
    """Two-point support whose centre of pressure is the eccentric A centre."""
    load = A_MASS_KG*STANDARD_GRAVITY/2
    return load, load


def _internal_preload(index, side, load):
    time_s = EVENT_TIMES_S[index]
    suffix = "left" if side < 0 else "right"
    port_a = f"B.block.top_{suffix}"
    port_b = f"A.block.bottom_{suffix}"
    position = _port_position(_objects_at(index), port_a)
    torque = (0.0, position[0]*load, 0.0)
    return MeasuredContactPreload(
        port_a, port_b, position, (0, 0, -1),
        (0, 0, -load*WINDOW_S), tuple(value*WINDOW_S for value in torque),
        WINDOW_S, time_s-WINDOW_S, time_s,
    )


def _internal_preloads(index):
    first, second = expected_contact_loads()
    return (_internal_preload(index, -1, first),
            _internal_preload(index, 1, second))


def expected_grip_wrench(z_m, side):
    """Independent side-grip force, group-origin moment and friction margin."""
    vertical = TOTAL_WEIGHT_N/2
    normal = -side*GRIP_NORMAL_N
    moment = side*(z_m*GRIP_NORMAL_N+GRIP_X_M*vertical)
    moment -= A_WEIGHT_MOMENT_NM/2
    margin = GRIP_MU*GRIP_NORMAL_N-vertical
    return (normal, 0.0, vertical), (0.0, moment, 0.0), margin


def _support_preload(index, side):
    time_s = EVENT_TIMES_S[index]
    z_b = LIFT_M if index == 2 else 0.0
    suffix = "left" if side < 0 else "right"
    port = f"B.block.grip_{suffix}"
    position = _port_position(_objects_at(index), port)
    force, torque, _ = expected_grip_wrench(z_b, side)
    normal = (float(-side), 0.0, 0.0)
    return MeasuredSupportPreload(
        port, position, normal,
        tuple(value*WINDOW_S for value in force),
        tuple(value*WINDOW_S for value in torque),
        WINDOW_S, time_s-WINDOW_S, time_s,
    )


def _hold_and_supports():
    holds = tuple(
        ContactRecord.sustained(
            EVENT_TIMES_S[0]-WINDOW_S,
            DURATION_S-EVENT_TIMES_S[0]+WINDOW_S,
            load, port_a=f"B.block.top_{suffix}",
            port_b=f"A.block.bottom_{suffix}", normal=(0, 0, -1),
        )
        for suffix, load in zip(("left", "right"), expected_contact_loads())
    )
    table = ExternalSupportRecord(
        0.0, "B.block.bottom", (0, 0, 1), RADIUS_M, None,
        (LoadInterval(0.0, 0.10, 1.0, 0.0),
         LoadInterval(EVENT_TIMES_S[3]-WINDOW_S,
                      DURATION_S-EVENT_TIMES_S[3]+WINDOW_S, 1.0, 0.0)),
    )
    interval = LoadInterval(0.0, EVENT_TIMES_S[3]-0.10-WINDOW_S,
                            1.0, 0.0)
    grips = tuple(
        ExternalSupportRecord(
            0.10, f"B.block.grip_{suffix}",
            (float(-side), 0.0, 0.0), RADIUS_M, None, (interval,),
        )
        for suffix, side in (("left", -1), ("right", 1))
    )
    return holds, (table,)+grips


def _table_support_preload(index):
    time_s = EVENT_TIMES_S[index]
    start_s = time_s-WINDOW_S
    position = _port_position(_objects_at(index), "B.block.bottom")
    force = (0.0, 0.0, TOTAL_WEIGHT_N)
    torque = (0.0, -A_WEIGHT_MOMENT_NM, 0.0)
    return MeasuredSupportPreload(
        "B.block.bottom", position, (0, 0, 1),
        tuple(value*WINDOW_S for value in force),
        tuple(value*WINDOW_S for value in torque),
        WINDOW_S, start_s, start_s+WINDOW_S,
    )


def _support_preloads(index):
    if index < 2 or index == 3:
        return (_table_support_preload(index),)
    return tuple(_support_preload(index, side) for side in (-1, 1))


def _microphones():
    specs = (
        MicrophoneSpec("far", MicrophonePose((1.5, 0.0, 0.5))),
        MicrophoneSpec("near", MicrophonePose((0.35, 0.0, 0.15))),
    )
    frames = (
        MicrophoneFrame(0.0, tuple(spec.pose for spec in specs)),
        MicrophoneFrame(DURATION_S, tuple(spec.pose for spec in specs)),
    )
    return specs, frames


def _event_frames(events):
    return tuple(
        GroupObjectFrame(event.time_s, _objects_at(index))
        for index, event in enumerate(events)
    )


def _observation():
    holds, supports = _hold_and_supports()
    events = _events()
    specs, frames = _microphones()
    preloads = tuple(
        preload for index in range(4) for preload in _internal_preloads(index)
    )
    support_preloads = tuple(
        preload for index in range(4) for preload in _support_preloads(index)
    )
    return CausalSceneObservation(
        "group_impact", DURATION_S, round(DURATION_S*SR), 19,
        contact_mu=.35,
        group_objects=_objects_at(0), group_holds=holds,
        group_preloads=preloads, group_object_frames=_event_frames(events),
        group_supports=supports,
        group_support_preloads=support_preloads,
        group_auto_measured=True, events=list(events),
        microphones=specs, microphone_frames=frames,
        power_w_48k=np.zeros(round(DURATION_S*SR)),
    )


def _timeline(obs):
    holds, supports = _hold_and_supports()
    return compile_group_timeline(
        obs.group_objects, holds, obs.events, obs.duration_s,
        preloads=obs.group_preloads, object_frames=obs.group_object_frames,
        supports=supports,
        support_preloads=obs.group_support_preloads, auto_measured=True,
    )


@pytest.fixture(scope="module")
def scenario():
    observation = _observation()
    return Scenario(
        observation, _timeline(observation), _authored_ports(),
        _authored_positions(),
    )
