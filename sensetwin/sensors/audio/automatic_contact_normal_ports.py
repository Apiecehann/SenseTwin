"""Bind unclaimed point loads to the frozen group's bilateral ports."""

from dataclasses import dataclass, replace
from types import MappingProxyType

from .automatic_contact_geometry import unit
from .automatic_contact_impact_lineage import normal_binding
from .automatic_contact_matching import (
    _index_ports, _match_limits, _nearest_match,
)
from .automatic_contact_ports import authored_ports
from .automatic_contact_roles import _ignored
from .pbr_engine.core.normal_increment import NormalCapture
from .pbr_engine.core.point_binding import Binding


@dataclass(frozen=True)
class NormalPorts:
    binding: Binding
    capture: NormalCapture
    refs: MappingProxyType
    scenes: MappingProxyType


def map_normals(binding, scenes, registry, policy, cursor, events=()):
    """Resolve frozen geometry before advancing a staged impact cursor."""
    data = binding.contact_points()
    eligible, refs, ports = set(), {}, {}
    for point in _candidates(binding, registry):
        scene = _scene(scenes, point.world)
        pair = _members(point, scene, registry)
        if point.world not in ports:
            ports[point.world] = _ports(scene, policy)
        refs[point.ordinal] = _match(
            data, point, scene.frame, ports[point.world], pair, policy)
        eligible.add(point.interaction)
    current = normal_binding(binding, interactions=eligible)
    capture = cursor.advance(current, events)
    return NormalPorts(current, capture, MappingProxyType(refs),
                       MappingProxyType(dict(scenes)))


def _candidates(binding, registry):
    for step in binding.clock:
        yield from (p for p in step.points if _candidate(p, registry))


def _candidate(point, registry):
    if point.status != "ignored" or _ignored(point.shapes, registry):
        return False
    return any(s in registry.shape_members for s in point.shapes)


def _scene(scenes, world):
    if world not in scenes:
        raise ValueError("missing normal scene")
    return scenes[world]


def _members(point, scene, registry):
    pair = tuple(registry.shape_members.get(s) for s in point.shapes)
    bodies = tuple(registry.body_members.get(b) for b in point.bodies)
    names = tuple(scene.shape_members.get(s) for s in point.shapes)
    if None in pair or pair != bodies or pair != names:
        raise ValueError("missing or inconsistent bilateral mapping")
    return pair


def _ports(scene, policy):
    objects = (obj for item in scene.plan.groups for obj in item.group.members)
    # Frozen member poses already place authored ports in group coordinates.
    return _index_ports(authored_ports(objects, replace(policy,
                                                       group_frame=None)))


def _match(data, point, frame, ports, pair, policy):
    first, second = (ports.get(name) for name in pair)
    if not first or not second:
        raise ValueError("missing bilateral support ports")
    i = point.ordinal
    position = frame.point(data["point_world_m"][i])
    normal = unit(frame.vector(data["normal_a_to_b"][i]))
    match = _nearest_match(first, second, position, normal,
                           _match_limits(policy), "bilateral support pairs")
    return tuple(port.name for port in match)
