"""Linearize measured, compressive point contacts between physical banks."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..core.point_binding import absolute_sample
from ..physics.admissible_solve import compressive_load
from ..physics.graph.contact_linear import contact_values
from ..physics.graph.contact_patch import boundary_names
from ..physics.graph.contact_profile import ContactProfile
from ..physics.graph.junctions import JunctionContext
from ..physics.graph.spec import JunctionSpec, split_port_ref
from ..physics.group.compose import contact_radius
from .point_wrench import _inertia, point_pickup


@dataclass(frozen=True)
class Link:
    event: tuple
    anchors: tuple
    ports: tuple
    pickup: dict
    active: int
    stiffness: float
    damping: float
    tolerance: float


def _surface(members, world, ref):
    _, compiled = members[world, ref.partition(".")[0]]
    name, port_id = split_port_ref(ref)
    element = next(e for e in compiled.spec.elements if e.id == name)
    named = boundary_names(compiled.spec).get(name, frozenset())
    return element, port_id, named


def _port(side):
    element, port_id, _ = side
    return next(p for p in element.ports if p.id == port_id)


@lru_cache(maxsize=128)
def _unit(refs, sides):
    faces = tuple(map(_port, sides))
    if any(p.kind not in ("point", "area") for p in faces):
        return None
    if all(p.radius_m is None for p in faces):
        return None
    return _coefficients(refs, sides, contact_radius(*faces))


def _coefficients(refs, sides, radius):
    elements = {e.id: e for e, _, _ in sides}
    solids = {e.id: _inertia(e, names)[2] for e, _, names in sides}
    materials = (s.material for s in solids.values())
    if any(m is None or m.is_liquid for m in materials):
        return None
    profile = ContactProfile(1., radius)
    junction = JunctionSpec("point", "contact", refs, contact_profile=profile)
    return contact_values(junction, JunctionContext(solids, elements, {}, 0))


def _measured(data, i, count):
    load, _ = compressive_load(data["force_on_body0_world_n"][i],
                               data["normal_a_to_b"][i])
    if "point0_local_m" not in data:
        return load, count, ()
    anchors = tuple(tuple(data[f"point{k}_local_m"][i]) for k in (0, 1))
    return load, count, anchors


def _evidence(step, data, i):
    start = absolute_sample(step.start_s)
    if i >= 0:
        return _measured(data, i, absolute_sample(step.end_s) - start)
    item = step.predictions[-i - 1]
    load, _ = compressive_load(item.wrench[:3], item.normal)
    return load, absolute_sample(item.stop_s) - start, item.source.anchors


def _link(projected, evidence, law, tolerance):
    load, count, anchors = evidence
    # Hertz tangent scales as F^(1/3), dashpot as sqrt(k).
    scale = np.cbrt(load)
    first, second = projected.sides
    position, axis = projected.position, projected.normal
    pickup = {
        first[0]: point_pickup(position, *first[1]) @ axis,
        second[0]: point_pickup(position, *second[1]) @ -axis,
    }
    refs = projected.refs
    if projected.point.shapes != projected.event[1]:
        anchors = anchors[::-1]
        refs = refs[::-1]
    return Link(projected.event, anchors, refs, pickup, count,
                law[0] * scale, law[1] * np.sqrt(scale), tolerance)


def _candidate(projected, evidence, members, policy):
    first, second = projected.sides
    if first[0] == second[0] or evidence[0] == 0:
        return None
    return _interbank(projected, evidence, members, policy)


def _interbank(projected, evidence, members, policy):
    if not any(len(base[1]) for _, base in projected.sides):
        return None
    world = projected.point.world
    sides = tuple(_surface(members, world, r) for r in projected.refs)
    law = _unit(projected.refs, sides)
    if law is not None:
        return _link(projected, evidence, law, policy.capture_radius_m)


def links(normals, step, data, projections, members):
    """Use measured preload even when reconstruction replaces the drive."""
    policy = normals.binding.context.policy
    result = []
    for i, projection in projections.items():
        link = _candidate(projection, _evidence(step, data, i), members,
                          policy)
        if link is not None:
            result.append(link)
    return tuple(sorted(result, key=_order))


def _order(link):
    return link.event, link.ports, link.anchors, link.stiffness


def _distance(a, b):
    if a.ports != b.ports:
        return np.inf
    if not a.anchors or not b.anchors:
        return 0.
    return np.linalg.norm(np.subtract(a.anchors, b.anchors), axis=1).max()


def _matches(old, new):
    if not old or not new:
        return {}
    distance = np.array([[_distance(a, b) for b in new]
                         for a in old.values()])
    tolerance = np.array([b.tolerance for b in new])
    feasible = distance <= tolerance
    penalty = tolerance.max() * (len(new) + 1)
    rows, cols = linear_sum_assignment(np.where(feasible, distance, penalty))
    return _pairs(tuple(old), rows, cols, feasible)


def _pairs(keys, rows, cols, feasible):
    return {j: keys[i] for i, j in zip(rows, cols, strict=True)
            if feasible[i, j]}


def _group(links):
    result = defaultdict(list)
    for link in links:
        result[link.event].append(link)
    return result


def track(previous, current):
    """Associate in both material frames, independent of solver row IDs."""
    old = defaultdict(dict)
    for key, link in previous.items():
        old[link.event][key] = link
    result = {}
    for event, group in _group(current).items():
        _assign(old[event], event, group, result)
    return result


def _assign(old, event, group, result):
    matches = _matches(old, group)
    slots = range(len(group) + len(old))
    fresh = ((event, i) for i in slots if (event, i) not in old)
    for i, link in enumerate(group):
        key = matches[i] if i in matches else next(fresh)
        result[key] = link
