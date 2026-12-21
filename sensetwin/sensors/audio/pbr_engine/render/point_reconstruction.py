"""Bind each completed point to its own causal wrench envelope."""

from dataclasses import dataclass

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


def _motion(data, i):
    normal = np.array(data["normal_a_to_b"][i], dtype=float)
    normal /= np.linalg.norm(normal)
    velocity = np.array([data["relative_velocity_m_s"][i],
                         data["post_relative_velocity_m_s"][i]], float)
    axial = velocity @ normal
    return axial, velocity - axial[:, None] * normal


def _paths(data, point, tangent, faces):
    # Relative velocity is A minus B. B traces -v across A and vice versa.
    i = point.ordinal
    q = np.array([data["pose0"][i, 3:], data["pose1"][i, 3:]], float)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    local = _rotate(np.stack((-tangent, tangent)), q[:, None], inverse=True)
    for k, side in enumerate(faces):
        anchor = data[f"point{k}_local_m"][i]
        yield SurfacePath(point.shapes[k], side.material, anchor, *local[k])


def _path(item, data, dt, pair):
    faces, radius = pair
    samples = round(dt * SR)
    axial, tangent = _motion(data, item.point.ordinal)
    onset, width = _pulse(item, data, samples, axial, faces, radius)
    if not width and not np.any(tangent):
        return None
    a, b = _paths(data, item.point, tangent, faces)
    return ContactPath(samples, item.point.world, item.impulse_ns / dt,
                       radius, a, b, onset, width)


def _eligible(item):
    return item.point.participates and item.impulse_ns > 0.


def _step(normals, index, data, rows, cache):
    dt = float(data["duration_s"][index])
    completed = normals.capture.steps[index]
    for item in filter(_eligible, completed.increments):
        pair = _contact(normals, item.point, rows, cache)
        if pair is not None:
            yield item.identity, _path(item, data, dt, pair)


def _bound(items):
    binding = None
    for normals, index in items:
        if binding is not normals.binding:
            binding = normals.binding
            data = binding.contact_points()
            rows = original_rows(binding, binding.original_rows)
        yield normals, index, data, rows


def _inputs(items):
    cache = {}
    for normals, index, data, rows in _bound(items):
        # Legacy playback lacks measured surface frames.
        if "fault_count" in data:
            yield from _step(normals, index, data, rows, cache)


def reconstruction(batch, items, seed):
    """Prepare independent envelopes once for all observed substeps."""
    paths = {key: path for key, path in _inputs(items) if path is not None}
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
