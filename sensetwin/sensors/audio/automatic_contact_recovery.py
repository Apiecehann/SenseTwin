"""Transport compatible measured surface loads over short invalid spans."""

from collections import defaultdict
from dataclasses import replace

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from .automatic_contact_geometry import matrix
from .pbr_engine.core.point_binding import (
    Prediction, SurfaceLoad, absolute_sample,
)
from .pbr_engine.physics.admissible_solve import _load
from .pbr_engine.render.point_wrench import _ports, original_rows

_HORIZON_S = 0.001


def recover(mapped, previous):
    """Keep synthetic inputs separate from the immutable solver columns."""
    binding = mapped.binding
    if not any(step.faults for step in binding.clock):
        return mapped
    clock = _steps(mapped, previous)
    return replace(mapped, binding=replace(binding, clock=tuple(clock)))


def _steps(mapped, previous):
    binding = mapped.binding
    clock = []
    data = binding.contact_points()
    prior = previous.binding.clock[-1] if previous is not None else None
    opening = previous
    for step in binding.clock:
        step = _recover_step(step, mapped, data, opening, prior)
        clock.append(step)
        opening, prior = mapped, step
    return clock


def _recover_step(step, mapped, data, opening, prior):
    if not step.faults or prior is None:
        return step
    loads = _predict(step, mapped, data, opening, prior)
    return replace(step, predictions=tuple(loads))


def _predict(step, mapped, data, opening, prior):
    # A partially observed manifold cannot identify the missing load.
    measured = {p.interaction for p in step.points}
    unknown = _unmeasured(step)
    for key in sorted(unknown.keys() - measured):
        sources = _history(opening, prior, key)
        radius = mapped.binding.context.policy.capture_radius_m
        if _matches(sources, unknown[key], radius, data):
            yield from _transport(sources, data, step, mapped)


def _unmeasured(step):
    groups = defaultdict(list)
    for fault in step.faults:
        if fault.reason != 5:
            groups[fault.interaction].append(fault.ordinal)
    return groups


def _matches(sources, indices, radius, data):
    """Use any intact local coordinates to reject a different surface."""
    if len(sources) != len(indices):
        return False
    old = np.asarray([s.anchors for s in sources], float)
    new = np.stack([data[f"fault_point{k}_local_m"][indices]
                    for k in (0, 1)], axis=1)
    return _nearby(old, new, radius)


def _nearby(old, new, radius):
    # Equal counts let wholly unknown rows take the remaining sources.
    known = new[np.isfinite(new).any(axis=(1, 2))]
    if not len(known):
        return True
    edges = np.empty((len(known), len(old)), bool)
    for i, row in enumerate(known):
        delta = np.where(np.isfinite(row), old - row, 0.)
        edges[i] = np.linalg.norm(delta, axis=-1).max(axis=-1) <= radius
    graph = csr_matrix(edges)
    matched = maximum_bipartite_matching(graph, perm_type="column")
    return bool(np.all(matched >= 0))


def _history(opening, prior, key):
    rows = tuple(p.source for p in prior.predictions
                 if p.source.point.interaction == key)
    if rows:
        return rows
    data = opening.binding.contact_points()
    if "fault_count" not in data:
        return ()
    points = (p for p in prior.points if p.interaction == key)
    sources = tuple(_source(opening, prior, data, p)
                    for p in points if p.participates)
    return _stable(opening, key, sources)


def _stable(opening, key, sources):
    # Per-capture generated mesh ports may have been reassigned.
    scene = opening.scenes.get(key[0])
    generated = getattr(scene, "bearing_owners", {})
    if any(not generated.keys().isdisjoint(s.ports) for s in sources):
        return ()
    return sources


def _source(mapped, step, data, point):
    i = point.ordinal
    # Freeze in A's material frame. Free torque is about the midpoint.
    inverse = _rotation(data["pose0"][i]).T
    force, couple = _load(data, point).reshape(2, 3)
    anchors = tuple(tuple(data[f"point{k}_local_m"][i]) for k in (0, 1))
    normal = tuple(inverse @ data["normal_a_to_b"][i])
    return SurfaceLoad(
        point, mapped.binding.sample_index, step.end_s, _refs(mapped, point),
        anchors, normal, tuple(inverse @ force), tuple(inverse @ couple))


def _refs(mapped, point):
    if point.ordinal in mapped.refs:
        return mapped.refs[point.ordinal]
    binding = mapped.binding
    rows = original_rows(binding, binding.original_rows)
    scene = mapped.scenes[point.world]
    return _ports(point, rows[point.owner], scene.shape_members)


def _transport(sources, data, step, mapped):
    frames = data["body_pose_pre"][step.substep_index]
    poses = dict(zip(data["pose_body"], frames, strict=True))
    for source in sources:
        stop = min(step.end_s, source.end_s + _HORIZON_S)
        if _active(source, poses, mapped, step, stop):
            yield _move(source, stop, poses)


def _active(source, poses, mapped, step, stop):
    if absolute_sample(stop) <= absolute_sample(step.start_s):
        return False
    return _compatible(source, poses, mapped)


def _compatible(source, poses, mapped):
    point = source.point
    if not set(point.bodies) <= poses.keys():
        return False
    scene = mapped.scenes.get(point.world)
    if scene is None:
        return False
    return _registered(source, mapped.binding.context, scene)


def _registered(source, context, scene):
    shapes = source.point.shapes
    if tuple(context.shape_body.get(s) for s in shapes) != source.point.bodies:
        return False
    members = tuple(scene.shape_members.get(s) for s in shapes)
    return members == tuple(port.split(".", 1)[0] for port in source.ports)


def _rotation(pose):
    q = np.asarray(pose[3:], dtype=float)
    return np.asarray(matrix(q / np.linalg.norm(q)))


def _move(source, stop, poses):
    a, b = (poses[body] for body in source.point.bodies)
    rotation = _rotation(a)
    first = a[:3] + rotation @ source.anchors[0]
    second = b[:3] + _rotation(b) @ source.anchors[1]
    center = tuple(.5 * (first + second))
    normal = tuple(rotation @ source.normal)
    wrench = (*rotation @ source.force, *rotation @ source.couple)
    return Prediction(source, stop, center, normal, wrench)
