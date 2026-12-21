"""Bind each completed point to its own causal wrench envelope."""

from dataclasses import dataclass
from itertools import groupby

import numpy as np

from ..core.constants import SR
from ..core.contact_law import hertz_duration, reduced_modulus
from ..material.si.catalog import resolve_si_material
from ..physics.graph.spec import split_port_ref
from ..physics.group.contact_law import (
    _element, _member, _owner, _port, series_radius,
)
from ..physics.posed_geometry import _rotate
from .point_wrench import _ports, original_rows
from .surface_field import ContactPath, SurfacePath, profiles


@dataclass(frozen=True)
class _Face:
    material: object
    contact_radius_m: float | None
    inverse_mass: float


def _face(plan, ref):
    name, port = split_port_ref(ref)
    member = _member(plan, ref)
    element = _element(_owner(plan, ref).compiled.spec, name)
    surface = _port(element, port)
    material = resolve_si_material(element.material)
    inverse = 0. if member.is_static else 1. / member.mass_kg
    return _Face(material, surface.radius_m, inverse)


def _pair(plan, refs):
    try:
        faces = tuple(_face(plan, ref) for ref in refs)
    except KeyError:
        return None
    curved = any(s.contact_radius_m for s in faces)
    elastic = all(not s.material.is_liquid for s in faces)
    if not all((curved, elastic)):
        return None
    return faces, series_radius(*faces)


def _contact(normals, point, rows, cache):
    scene = normals.scenes[point.world]
    refs = normals.refs.get(point.ordinal)
    if refs is None:
        refs = _ports(point, rows[point.owner], scene.shape_members)
    key = id(scene.plan), refs
    if key not in cache:
        cache[key] = _pair(scene.plan, refs)
    return cache[key]


def _approach(data, index, speed):
    if data["gap_valid"][index]:
        return max(0., float(data["signed_gap_m"][index])) / speed
    return 0.


def _pulse(item, data, samples, axial, faces, radius):
    v, post = axial
    fresh = item.start_s == item.onset_s
    inverse = sum(side.inverse_mass for side in faces)
    if not all((fresh, v > 0., post < v, inverse > 0.)):
        return 0., 0.
    onset = _approach(data, item.point.ordinal, v)
    if onset * SR >= samples:
        return 0., 0.
    modulus = reduced_modulus(*(side.material for side in faces))
    return onset, hertz_duration(1. / inverse, radius, modulus, v)


def _motion(data, indices):
    """Project opening and closing velocities for one point or a batch."""
    normal = data["normal_a_to_b"][indices].astype(float)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    velocity = np.stack((data["relative_velocity_m_s"][indices],
                         data["post_relative_velocity_m_s"][indices]),
                        axis=-2, dtype=float)
    axial = (velocity @ normal[..., None])[..., 0]
    return axial, velocity - axial[..., None] * normal[..., None, :]


def _local(data, indices, tangent):
    # B traces -v across A and A traces +v across B.
    q = np.stack((data["pose0"][indices, 3:], data["pose1"][indices, 3:]),
                 axis=-2, dtype=float)
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    slip = np.stack((-tangent, tangent), axis=-3)
    return _rotate(slip, q[..., None, :], inverse=True)


def _surfaces(data, point, faces, local):
    i = point.ordinal
    a = SurfacePath(point.shapes[0], faces[0].material,
                    data["point0_local_m"][i], *local[0])
    b = SurfacePath(point.shapes[1], faces[1].material,
                    data["point1_local_m"][i], *local[1])
    return a, b


def _paths(data, point, tangent, faces):
    """Yield both surface paths for a single measured solver point."""
    local = _local(data, point.ordinal, tangent)
    yield from _surfaces(data, point, faces, local)


def _path(data, entry, pulse, local):
    item, dt, (faces, radius) = entry
    a, b = _surfaces(data, item.point, faces, local)
    return ContactPath(round(dt * SR), item.point.world, item.impulse_ns / dt,
                       radius, a, b, *pulse)


def _batch_paths(data, entries):
    if not entries:
        return
    indices = np.array([item.point.ordinal for item, _, _ in entries])
    axial, tangent = _motion(data, indices)
    pulses = [_pulse(item, data, round(dt * SR), speed, *pair)
              for (item, dt, pair), speed in zip(entries, axial, strict=True)]
    moving = np.any(tangent, axis=(1, 2))
    active = np.flatnonzero(moving | np.array([bool(p[1]) for p in pulses]))
    local = _local(data, indices[active], tangent[active])
    for i, velocities in zip(active, local, strict=True):
        path = _path(data, entries[i], pulses[i], velocities)
        yield entries[i][0].identity, path


def _eligible(item):
    return item.point.participates and item.impulse_ns > 0.


def _step(normals, index, data, rows, cache):
    dt = float(data["duration_s"][index])
    completed = normals.capture.steps[index]
    for item in filter(_eligible, completed.increments):
        pair = _contact(normals, item.point, rows, cache)
        if pair is not None:
            yield item, dt, pair


def _capture(items, cache):
    binding = items[0][0].binding
    data = binding.contact_points()
    rows = original_rows(binding, binding.original_rows)
    # Legacy playback lacks measured surface frames.
    if "fault_count" in data:
        entries = [entry for normals, index in items
                   for entry in _step(normals, index, data, rows, cache)]
        yield from _batch_paths(data, entries)


def _inputs(items):
    cache = {}
    for _, capture in groupby(items, key=lambda x: id(x[0].binding)):
        yield from _capture(tuple(capture), cache)


def reconstruction(batch, items, seed):
    """Prepare independent envelopes once for all observed substeps."""
    paths = dict(_inputs(items))
    if not paths:
        return None
    weights = profiles(batch, tuple(paths.values()), seed)
    envelopes = dict(zip(paths, weights, strict=True))

    def apply(normals, index, loads):
        sample = normals.binding.sample_index
        for ordinal, wrench in loads.items():
            weights = envelopes.get((sample, ordinal))
            if weights is not None:
                wrench *= weights
        return loads

    return apply
