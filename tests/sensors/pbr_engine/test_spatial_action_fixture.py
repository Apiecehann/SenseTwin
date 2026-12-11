"""Authored SI fixture for the spatial arbitrary-action acceptance tests."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import SR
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
HALF_HEIGHT_M = 0.02
HALF_WIDTH_M = 0.04
A_ON_B_Z_M = 2 * HALF_HEIGHT_M
LIFT_M = 0.06
EVENT_TIMES_S = (0.02, 0.06, 0.12, 0.18)
ENERGY_J = 1.0e-6
RADIUS_M = 0.01
WINDOW_S = 0.001


@dataclass(frozen=True)
class Scenario:
    observation: CausalSceneObservation
    timeline: object
    ports: tuple
    positions: tuple


def _block_scene():
    ports = (
        PortSpec("top", "point", position=(0, 0, HALF_HEIGHT_M),
                 normal=(0, 0, 1), radius_m=RADIUS_M),
        PortSpec("bottom", "point", position=(0, 0, -HALF_HEIGHT_M),
                 normal=(0, 0, -1), radius_m=RADIUS_M),
        PortSpec("side", "point", position=(HALF_WIDTH_M, 0, 0),
                 normal=(1, 0, 0), radius_m=RADIUS_M),
    )
    element = ElementSpec(
        "block", "solid", "hardwood", (0.08, 0.08, 0.04),
        boundary="free", ports=ports, max_modes=6,
    )
    refs = tuple(f"block.{port.id}" for port in ports)
    return AssemblySpec(
        (element,), (), contact_ports=refs, support_ports=refs,
    )


def _member(name, z_m):
    return GroupObject(
        name, _block_scene(), mass_kg=0.2,
        pose=ObjectPose(position=(0.0, 0.0, z_m)),
    )


def _objects_at(index):
    z_b = LIFT_M if index == 2 else 0.0
    return (_member("A", z_b + A_ON_B_Z_M), _member("B", z_b))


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
        _strike(0, "B.block.top", "A.block.bottom"),
        _strike(1, "A.block.side", "B.block.side"),
        _strike(2, "B.block.side", "A.block.side"),
        _strike(3, "B.block.top", "A.block.bottom"),
    )


def _authored_ports():
    return (
        ("B.block.top", "A.block.bottom"),
        ("A.block.side", "B.block.side"),
        ("B.block.side", "A.block.side"),
        ("B.block.top", "A.block.bottom"),
    )


def _port_position(objects, ref):
    name = ref.partition(".")[0]
    port = ref.rsplit(".", 1)[1]
    member = next(item for item in objects if item.id == name)
    local = {
        "top": (0.0, 0.0, HALF_HEIGHT_M),
        "bottom": (0.0, 0.0, -HALF_HEIGHT_M),
        "side": (HALF_WIDTH_M, 0.0, 0.0),
    }[port]
    return member.pose.apply(local)


def _authored_positions():
    rows = []
    for index, (port_a, port_b) in enumerate(_authored_ports()):
        objects = _objects_at(index)
        rows.append((_port_position(objects, port_a),
                     _port_position(objects, port_b)))
    return tuple(rows)


def _internal_preload(index):
    time_s = EVENT_TIMES_S[index]
    position = _port_position(_objects_at(index), "A.block.bottom")
    return MeasuredContactPreload(
        "B.block.top", "A.block.bottom", position, (0, 0, -1),
        (0, 0, -2 * WINDOW_S), (0, 0, 0), WINDOW_S,
        time_s - WINDOW_S, time_s,
    )


def _support_preload(index):
    time_s = EVENT_TIMES_S[index]
    position = _port_position(_objects_at(index), "B.block.side")
    return MeasuredSupportPreload(
        "B.block.side", position, (0, 0, 1), (0, 0, 2 * WINDOW_S),
        (0, 0, 0), WINDOW_S, time_s - WINDOW_S, time_s,
    )


def _hold_and_support():
    hold = ContactRecord.sustained(
        EVENT_TIMES_S[0] - WINDOW_S, DURATION_S - EVENT_TIMES_S[0] + WINDOW_S,
        2.0, port_a="B.block.top", port_b="A.block.bottom",
        normal=(0, 0, -1),
    )
    interval = LoadInterval(0.0, DURATION_S - 0.10, 2.0, 0.0)
    support = ExternalSupportRecord(
        0.10, "B.block.side", (0, 0, 1), RADIUS_M, None, (interval,),
    )
    return hold, support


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
    hold, support = _hold_and_support()
    events = _events()
    specs, frames = _microphones()
    preloads = tuple(_internal_preload(index) for index in range(4))
    support_preloads = tuple(
        _support_preload(index) for index in (2, 3))
    return CausalSceneObservation(
        "group_impact", DURATION_S, round(DURATION_S * SR), 19,
        group_objects=_objects_at(0), group_holds=(hold,),
        group_preloads=preloads, group_object_frames=_event_frames(events),
        group_supports=(support,),
        group_support_preloads=support_preloads,
        group_auto_measured=True, events=list(events),
        microphones=specs, microphone_frames=frames,
        power_w_48k=np.zeros(round(DURATION_S * SR)),
    )


def _timeline(obs):
    hold, support = _hold_and_support()
    return compile_group_timeline(
        obs.group_objects, (hold,), obs.events, obs.duration_s,
        preloads=obs.group_preloads, object_frames=obs.group_object_frames,
        supports=(support,),
        support_preloads=obs.group_support_preloads, auto_measured=True,
    )


@pytest.fixture(scope="module")
def scenario():
    observation = _observation()
    return Scenario(
        observation, _timeline(observation), _authored_ports(),
        _authored_positions(),
    )
