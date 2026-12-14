"""Synthetic WP1-shaped captures for the pure WP2 producer tests."""
from __future__ import annotations

from types import SimpleNamespace

from sensetwin.sensors.audio.automatic_contact_mapping import (
    ContactIdentityRegistry,
)
from sensetwin.sensors.audio.automatic_contact_model import (
    AutomaticContactPolicy, FrameTransform,
)
from sensetwin.sensors.audio.newton_contact import GroupFrame

DT = 0.01


def pose(body_id, position=(0.0, 0.0, 0.0), quaternion=(0, 0, 0, 1)):
    return SimpleNamespace(body_id=body_id, position_world_m=position,
                           quaternion_world_xyzw=quaternion)


def contact(*, shape0=0, shape1=1, body0=10, body1=11,
            midpoint=(0.0, 0.0, 0.0), normal=(0, 0, 1),
            force=(0, 0, -10), torque=(0, 0, 0)):
    return SimpleNamespace(
        world=0, world_id=0, shape0=shape0, shape1=shape1,
        body0=body0, body1=body1,
        point0_world_m=midpoint, point1_world_m=midpoint,
        midpoint_world_m=midpoint, normal_a_to_b=normal,
        force_on_body0_world_n=force, torque_on_body0_contact_nm=torque)


def batch(index, contacts=(), *, a=(0, 0, 0), b=(0, 0, 0), sequence=None,
          time_s=None, duration=DT, event_poses=None, sample_index=None):
    time_s = index * DT if time_s is None else time_s
    return SimpleNamespace(
        sample_index=index if sample_index is None else sample_index,
        capture_sequence=index if sequence is None else sequence,
        time_s=time_s, duration_s=duration, contacts=tuple(contacts),
        contact_body_poses=(pose(10, a), pose(11, b), pose(-1)),
        event_body_poses=(pose(10, a), pose(11, b), pose(-1))
        if event_poses is None else tuple(event_poses),
        shape_labels=("A.shape", "B.shape", "ground", "ignored"),
        body_labels={10: "A", 11: "B", -1: "global"},
        shape_body={0: 10, 1: 11, 2: -1, 3: -1},
        shape_world={0: 0, 1: 0, 2: 0, 3: 0},
        body_world={10: 0, 11: 0, -1: 0}, dropped_samples=0,
        pair_summaries=(), pair_impact_runs=())


def objects(extra_ports=()):
    ports = (SimpleNamespace(id="p", kind="point", position=(0, 0, 0),
                             normal=(0, 0, -1), radius_m=0.01),) + extra_ports
    element = SimpleNamespace(id="face", ports=ports)
    spec = SimpleNamespace(elements=(element,), support_ports=tuple(
        f"face.{port.id}" for port in ports))
    result = []
    for member in ("A", "B"):
        own = ports if member == "A" else ports[:1]
        refs = tuple(f"face.{port.id}" for port in own)
        result.append(SimpleNamespace(id=member, pose=SimpleNamespace(
            apply=lambda value: value, apply_normal=lambda value: value),
            spec=SimpleNamespace(elements=(element,), support_ports=refs)))
    return tuple(result)


def sticky_scene():
    """Two members with two authored ports for nearest-mapping tests."""
    result = []
    for name in ("A", "B"):
        ports = tuple(
            SimpleNamespace(
                id=ref, kind="point", position=(x, 0, 0),
                normal=(0, 0, -1), radius_m=0.01,
            )
            for ref, x in (("p", 0), ("q", 1))
        )
        element = SimpleNamespace(
            id="face", ports=ports, material="hardwood")
        spec = SimpleNamespace(
            elements=(element,), support_ports=("face.p", "face.q"))
        pose = SimpleNamespace(
            apply=lambda value: value, apply_normal=lambda value: value)
        result.append(SimpleNamespace(
            id=name, pose=pose, spec=spec, mass_kg=0.2, is_static=False))
    return tuple(result)


def registry(*, transforms=None, external=False, ignored=(2,),
             extra_ports=False):
    external_shapes = frozenset({2}) if external else frozenset()
    ignored_shapes = frozenset(ignored) - external_shapes
    radii = {2: 0.5} if external else {}
    return ContactIdentityRegistry(
        {0: "A", 1: "B"},
        {10: "A", 11: "B", -1: -1}, external_shapes, ignored_shapes, radii,
        transforms or {"A": FrameTransform(), "B": FrameTransform()})


def policy(**changes):
    values = dict(establish_force_n=5.0, release_force_n=1.0,
                  establish_speed_m_s=1.0, min_duration_s=2 * DT,
                  release_duration_s=DT, capture_radius_m=0.001,
                  preload_window_s=DT)
    values.update(changes)
    return AutomaticContactPolicy(**values)


def support(**changes):
    values = dict(shape1=2, body1=-1)
    values.update(changes)
    return contact(**values)


def reversed_contact(value):
    return contact(shape0=value.shape1, shape1=value.shape0,
                   body0=value.body1, body1=value.body0,
                   normal=tuple(-item for item in value.normal_a_to_b),
                   force=tuple(-item for item in value.force_on_body0_world_n),
                    torque=tuple(
                        -item for item in value.torque_on_body0_contact_nm),
                   midpoint=value.midpoint_world_m)
