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


def map_normals(binding, scenes, registry, policy, cursor, events=(),
                steps=()):
    """Resolve frozen geometry before advancing a staged impact cursor."""
    data = binding.contact_points()
    eligible, refs, ports = set(), {}, {}
    unloaded = set()
    for step, point in _candidates(binding, registry):
        match = _located(step, point, data, scenes, registry, policy,
                         ports, steps, binding.sample_index)
        eligible.add(point.interaction)
        if match is None:
            unloaded.add(point.ordinal)
            continue
        refs[point.ordinal] = match
    current = normal_binding(binding, interactions=eligible, unloaded=unloaded)
    capture = cursor.advance(current, events, unloaded=unloaded)
    return NormalPorts(current, capture, MappingProxyType(refs),
                       MappingProxyType(dict(scenes)))


def _located(step, point, data, scenes, registry, policy, ports, steps,
             sample):
    try:
        cache = _cache(ports, steps, step, point.world, policy)
        return _resolve(data, point, scenes, registry, policy, cache, sample)
    except ValueError as exc:
        key = point.interaction
        raise ValueError(f"substep {step} {key} {exc}") from exc


def _cache(ports, steps, step, world, policy):
    if not steps:
        return ports
    if step not in ports:
        ports[step] = _placed(steps[step].objects, policy)
    return {world: ports[step]}


def _resolve(data, point, scenes, registry, policy, ports, sample):
    scene = _scene(scenes, point.world)
    pair = _members(point, scene, registry)
    if _unloaded(data, point.ordinal):
        return None
    placed = _world_ports(ports, point.world, scene, policy)
    return _match(data, point, scene, placed, pair, policy, sample)


def _unloaded(data, index):
    force = data["force_on_body0_world_n"][index]
    couple = data["torque_on_body0_contact_nm"][index]
    return not any(force) and not any(couple)


def _candidates(binding, registry):
    for step in binding.clock:
        for point in filter(lambda p: _candidate(p, registry), step.points):
            yield step.substep_index, point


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


def _world_ports(cache, world, scene, policy):
    if world not in cache:
        cache[world] = _ports(scene, policy)
    return cache[world]


def _ports(scene, policy):
    objects = (obj for item in scene.plan.groups for obj in item.group.members)
    return _placed(objects, policy)


def _placed(objects, policy):
    return _index_ports(authored_ports(objects, replace(policy,
                                                       group_frame=None)))


def _available(scene, ports, name, key):
    owners = getattr(scene, "bearing_owners", None)
    options = ports.get(name, ())
    if not owners:
        return options
    return tuple(p for p in options if p.name not in owners
                 or key in owners[p.name])


def _match(data, point, scene, ports, pair, policy, sample):
    frame = scene.frame
    first, second = (_available(scene, ports, name,
                                (sample, point.ordinal, shape))
                     for name, shape in zip(pair, point.shapes, strict=True))
    if not first or not second:
        raise ValueError("missing bilateral support ports")
    i = point.ordinal
    position = frame.point(data["point_world_m"][i])
    normal = unit(frame.vector(data["normal_a_to_b"][i]))
    match = _nearest_match(first, second, position, normal,
                           _match_limits(policy), "bilateral support pairs")
    return tuple(port.name for port in match)
