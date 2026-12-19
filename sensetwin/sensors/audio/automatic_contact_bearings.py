"""Prepare local supports from shape-local triangle assets."""

from collections import defaultdict
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from numpy.typing import ArrayLike

from .automatic_contact_geometry import unit
from .automatic_contact_matching import _match_limits
from .automatic_contact_normal_ports import _candidates
from .automatic_contact_ports import (
    _compressed, _inverse_rotation, _with_points,
)
from .pbr_engine.physics.graph.support_topology import (
    bearing_port, mesh_candidates,
)
from .pbr_engine.render.point_trial import Scene


@dataclass(frozen=True)
class BearingMesh:
    """Triangle asset in aligned member and element coordinates, in metres."""

    element_id: str
    vertices_m: ArrayLike
    triangles: ArrayLike
    side: int = -1
    edges: ArrayLike | None = None


@dataclass(frozen=True, kw_only=True)
class BearingScene(Scene):
    bearing_owners: MappingProxyType


def bearing_scene(plan, frame, shapes, microphones, owners):
    args = plan, frame, MappingProxyType(shapes), microphones
    if owners:
        return BearingScene(*args, bearing_owners=owners)
    return Scene(*args)


def _loaded(binding, frame):
    data = binding.contact_points()
    context = binding.context
    for step, point in _candidates(binding, context.registry):
        i = point.ordinal
        if point.world != context.world or not _compressed(data, i):
            continue
        position = frame.point(data["point_world_m"][i])
        normal = unit(frame.vector(data["normal_a_to_b"][i]))
        yield step, point, position, normal


def _poses(binding, members, place):
    if place is None:
        return dict.fromkeys(range(len(binding.clock)), members)
    return {step.substep_index: _members(row)
            for step, row in zip(binding.clock, place(binding))}


def _locations(bindings, frame, members, place, shapes):
    result = defaultdict(list)
    for binding in bindings:
        poses = _poses(binding, members, place)
        _collect(result, binding, frame, poses, shapes)
    return result


def _collect(result, binding, frame, poses, shapes):
    for step, point, position, normal in _loaded(binding, frame):
        key = binding.sample_index, point.ordinal
        for shape in shapes.keys() & set(point.shapes):
            pose = poses[step][shapes[shape]].pose
            result[shape].append((key, pose, position, normal))


def _ports(mesh, shape, member, locations, limits, owners):
    candidates = mesh_candidates(mesh.vertices_m, mesh.triangles,
                                 side=mesh.side, edges=mesh.edges)
    unique = {}
    for key, pose, position, normal in locations:
        inverse = _inverse_rotation(pose)
        arm = inverse @ np.subtract(position, pose.position)
        name = f"bearing_{shape}_{len(unique)}"
        port = bearing_port(candidates, arm, inverse @ normal, limits, name)
        port = unique.setdefault(port.position, port)
        ref = f"{member.id}.{mesh.element_id}.{port.id}"
        owners[ref].add((*key, shape))
    return tuple(unique.values())


def prepare(objects, shapes, bindings, frame, meshes, place=None):
    """Return augmented members and immutable generated port ownership."""
    if not meshes:
        return objects, None
    if not meshes.keys() <= shapes.keys():
        raise ValueError("unknown bearing shape")
    members = _members(objects)
    limits = _match_limits(bindings[0].context.policy)
    locations = _locations(bindings, frame, members, place, shapes)
    return _augment(meshes, members, shapes, locations, limits)


def _members(objects):
    members = {obj.id: obj for obj in objects}
    if len(members) != len(objects):
        raise ValueError("duplicate acoustic member")
    return members


def _augment(meshes, members, shapes, locations, limits):
    owners = defaultdict(set)
    for shape, mesh in sorted(meshes.items()):
        member = members[shapes[shape]]
        ports = _ports(mesh, shape, member, locations[shape], limits, owners)
        members[member.id] = _with_points(member, mesh.element_id, ports)
    frozen = {ref: frozenset(keys) for ref, keys in owners.items()}
    return tuple(members.values()), MappingProxyType(frozen)
