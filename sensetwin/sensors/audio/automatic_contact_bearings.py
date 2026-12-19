"""Prepare stationary supports from shape-local triangle assets."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import chain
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


def stationary_scene(plan, frame, shapes, microphones, owners):
    args = plan, frame, MappingProxyType(shapes), microphones
    if owners:
        return BearingScene(*args, bearing_owners=owners)
    return Scene(*args)


def _loaded(binding, frame):
    data = binding.contact_points()
    context = binding.context
    for _, point in _candidates(binding, context.registry):
        i = point.ordinal
        if point.world != context.world or not _compressed(data, i):
            continue
        position = frame.point(data["point_world_m"][i])
        normal = unit(frame.vector(data["normal_a_to_b"][i]))
        yield point.shapes, position, normal


def _locations(bindings, frame):
    result = defaultdict(dict)
    captures = (_loaded(binding, frame) for binding in bindings)
    for shapes, position, normal in chain.from_iterable(captures):
        for shape in shapes:
            result[shape][position, normal] = None
    return result


def _ports(mesh, shape, pose, locations, limits):
    candidates = mesh_candidates(mesh.vertices_m, mesh.triangles,
                                 side=mesh.side, edges=mesh.edges)
    inverse = _inverse_rotation(pose)
    unique = {}
    for position, normal in locations:
        arm = inverse @ np.subtract(position, pose.position)
        name = f"bearing_{shape}_{len(unique)}"
        port = bearing_port(candidates, arm, inverse @ normal, limits, name)
        unique.setdefault(port.position, port)
    return tuple(unique.values())


def prepare(objects, shapes, bindings, frame, meshes):
    """Return augmented members and immutable generated port ownership."""
    if not meshes:
        return objects, None
    if not meshes.keys() <= shapes.keys():
        raise ValueError("unknown bearing shape")
    members = _members(objects)
    limits = _match_limits(bindings[0].context.policy)
    locations = _locations(bindings, frame)
    return _augment(meshes, members, shapes, locations, limits)


def _members(objects):
    members = {obj.id: obj for obj in objects}
    if len(members) != len(objects):
        raise ValueError("duplicate acoustic member")
    return members


def _augment(meshes, members, shapes, locations, limits):
    owners = {}
    for shape, mesh in sorted(meshes.items()):
        member = members[shapes[shape]]
        ports = _ports(mesh, shape, member.pose, locations[shape], limits)
        members[member.id] = _with_points(member, mesh.element_id, ports)
        for port in ports:
            owners[f"{member.id}.{mesh.element_id}.{port.id}"] = shape
    return tuple(members.values()), MappingProxyType(owners)
