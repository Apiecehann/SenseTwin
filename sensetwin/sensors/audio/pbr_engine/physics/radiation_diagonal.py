"""Frequency-aligned diagonal of the direct listener projection."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace

import numpy as np

from .radiation_kernel import ABSOLUTE_PHASE, propagation_kernel
from .radiation_warp import defer_scale, flush_nodes, node_batch
from .radiation_track_blocks import _MAX_KERNEL_ELEMENTS, _block_sizes
from .radiation_track import (
    _frequencies, _require_live, _retarded_distance, _surfaces,
    _track_positions, _track_sampler, project_aperture_track,
)
@dataclass(frozen=True)
class _Plan:
    kind: str
    surfaces: tuple = ()
    children: tuple = ()
    indices: tuple = ()
    size: int = 0
    count: int = 0
    frequency_indices: tuple = ()
    aperture: object = None


def _readonly(surfaces):
    for surface in surfaces:
        for name in ("points", "weights", "modes"):
            getattr(surface, name).setflags(write=False)
    return tuple(surfaces)


def _child(aperture, frequencies, indices):
    plan = _prepare(aperture, frequencies)
    return replace(plan, frequency_indices=tuple(indices))


def _boundary_plan(aperture, frequencies):
    base = _prepare(aperture.base, frequencies)
    middle = base.count
    if middle != len(frequencies):
        base = _prepare(aperture.base, frequencies[:middle])
    base = replace(base, frequency_indices=tuple(range(middle)))
    boundary = _child(aperture.boundary, frequencies[middle:],
                      range(middle, len(frequencies)))
    return _Plan("concatenate", children=(base, boundary),
                 count=len(frequencies))


def _coordinate_plan(aperture, frequencies):
    children = []
    start = 0
    for each in (*aperture.rigid, aperture.modal):
        plan = _prepare(each, frequencies)
        stop = start + plan.count
        selected = frequencies[start:stop]
        if plan.count != len(frequencies):
            plan = _prepare(each, selected)
        children.append(replace(
            plan, frequency_indices=tuple(range(start, stop))))
        start = stop
    return _Plan("concatenate", children=tuple(children), count=start)


def _grouped_plan(aperture, frequencies):
    children = tuple(_child(each, frequencies[list(indices)], indices)
                     for indices, each in aperture.groups)
    indices = tuple(indices for indices, _ in aperture.groups)
    return _Plan("grouped", children=children, indices=indices,
                 size=aperture.size, count=len(frequencies))


def _live_plan(aperture, frequencies):
    surfaces = _surfaces(aperture, frequencies)
    if surfaces is None:
        return None
    count = (len(surfaces) if len(surfaces) != 1
             else len(surfaces[0].modes))
    return _Plan("surfaces", surfaces=_readonly(surfaces), count=count)
def _wrapper_plan(aperture, frequencies):
    from .graph.boundary_aperture import BoundaryAperture
    from .graph.drive_calibration import GroupedAperture
    from .graph.plate_rigid import _Coordinates

    cases = (
        (BoundaryAperture, _boundary_plan),
        (_Coordinates, _coordinate_plan),
        (GroupedAperture, _grouped_plan),
    )
    for kind, build in cases:
        if isinstance(aperture, kind):
            return build(aperture, frequencies)
    return None
def _prepare(aperture, frequencies):
    live = _live_plan(aperture, frequencies)
    if live is not None:
        return live
    wrapped = _wrapper_plan(aperture, frequencies)
    if wrapped is not None:
        return wrapped
    return _Plan("full", aperture=aperture, count=len(frequencies))


def _accumulate_nodes(surface, frequencies, distance, out):
    from .radiation_warp import dispatch_nodes

    if dispatch_nodes(distance.T, frequencies, surface.weights,
                      surface.modes, out):
        return
    frequency_block = max(1, _MAX_KERNEL_ELEMENTS // distance.size)
    for first in range(0, len(frequencies), frequency_block):
        last = first + frequency_block
        kernel = propagation_kernel(
            distance.T[None], frequencies[first:last, None, None],
            ABSOLUTE_PHASE)
        out[first:last] += np.einsum(
            "ftn,fn,n->ft", kernel, surface.modes[first:last],
            surface.weights)


def _project_surface(surface, frequencies, receivers, receiver_at,
                     sample_rate, sample_count):
    if len(frequencies) != len(surface.modes):
        raise ValueError("diagonal projection needs one mode per frequency")
    out = np.zeros((len(frequencies), sample_count), dtype=complex)
    times = np.arange(sample_count, dtype=float) / sample_rate
    nodes, _ = _block_sizes(
        len(surface.points), sample_count, len(frequencies))
    for first in range(0, len(surface.points), nodes):
        last = first + nodes
        distance = _retarded_distance(
            surface.points[first:last], receivers, times, receiver_at,
            sample_rate)
        part = type(surface)(
            surface.points[first:last], surface.weights[first:last],
            surface.modes[:, first:last], surface.prefactor)
        _accumulate_nodes(part, frequencies, distance, out)
    defer_scale(out, (surface.prefactor * frequencies)[:, None])
    return out


def _varying_surfaces(plan, frequencies, receivers, receiver_at, sample_rate):
    count = len(receivers)
    out = np.empty((len(frequencies), count), dtype=complex)
    parts = []
    for index, surface in enumerate(plan.surfaces):
        local = type(surface)(
            surface.points, surface.weights, surface.modes[index:index + 1],
            surface.prefactor)
        parts.append(_project_surface(
            local, frequencies[index:index + 1], receivers, receiver_at,
            sample_rate, count))
    flush_nodes()
    for index, part in enumerate(parts):
        out[index] = part[0]
    return out


def _project_surfaces(plan, frequencies, receivers, receiver_at, sample_rate):
    if len(plan.surfaces) == 1:
        return _project_surface(
            plan.surfaces[0], frequencies, receivers, receiver_at, sample_rate,
            len(receivers))
    return _varying_surfaces(
        plan, frequencies, receivers, receiver_at, sample_rate)


def _project_concatenated(plan, frequencies, receivers, receiver_at,
                          sample_rate):
    parts = [
        _evaluate(child, frequencies, receivers, receiver_at, sample_rate)
        for child in plan.children
    ]
    flush_nodes()
    return np.concatenate(parts, axis=0)


def _project_grouped(plan, frequencies, receivers, receiver_at, sample_rate):
    out = np.zeros((len(frequencies), len(receivers)), dtype=complex)
    parts = [
        (indices, _evaluate(child, frequencies, receivers, receiver_at,
                            sample_rate))
        for indices, child in zip(plan.indices, plan.children)
    ]
    flush_nodes()
    for indices, local in parts:
        out[list(indices)] = local
    return out


def _project_full(plan, frequencies, receivers, receiver_at, sample_rate):
    full = project_aperture_track(
        plan.aperture, frequencies, receivers, receiver_at, sample_rate)
    flush_nodes()
    return np.diagonal(full, axis1=0, axis2=2).T


_EVALUATORS = {
    "surfaces": _project_surfaces,
    "concatenate": _project_concatenated,
    "grouped": _project_grouped,
    "full": _project_full,
}


def _evaluate(plan, frequencies, receivers, receiver_at, sample_rate):
    values = frequencies
    if plan.frequency_indices:
        values = frequencies[list(plan.frequency_indices)]
    return _EVALUATORS[plan.kind](
        plan, values, receivers, receiver_at, sample_rate)


def _plan_bytes(plan):
    payload = sum(getattr(getattr(surface, name, None), "nbytes", 0)
                  for surface in plan.surfaces
                  for name in ("points", "weights", "modes"))
    return payload + sum(map(_plan_bytes, plan.children))
def _entry_bytes(key, plan):
    return 0 if plan is None else _plan_bytes(plan) + 8 * len(key[1])
class _ProjectionCache:
    """Bounded read-only plans owned by one body source."""

    def __init__(self, groups=(), *, max_entries=64,
                 max_bytes=64 * 1024 * 1024):
        self._plans = OrderedDict()
        self._fixed_keys = set()
        self._max_entries = max_entries
        self._max_bytes = max_bytes
        self._bytes = 0
        for group in groups:
            key = self._key(group.aperture, group.frequencies)
            self._fixed_keys.add(key)
            self._prepare(group.aperture, group.frequencies)

    @staticmethod
    def _key(aperture, frequencies):
        return id(aperture), tuple(float(value) for value in frequencies)

    def _store(self, key, plan):
        size = _entry_bytes(key, plan)
        if size > self._max_bytes:
            return
        old = self._plans.pop(key, None)
        self._bytes -= _entry_bytes(key, old)
        while self._full(size):
            old_key, old_plan = self._plans.popitem(last=False)
            self._bytes -= _entry_bytes(old_key, old_plan)
        self._plans[key] = plan
        self._bytes += size

    def _full(self, size):
        return bool(self._plans) and (
            len(self._plans) >= self._max_entries
            or self._bytes + size > self._max_bytes)

    def _prepare(self, aperture, frequencies):
        key = self._key(aperture, frequencies)
        cached = self._plans.get(key)
        if cached is not None:
            self._plans.move_to_end(key)
            return cached
        plan = _prepare(aperture, np.asarray(frequencies, dtype=float))
        if key in self._fixed_keys:
            self._store(key, plan)
        return plan

    def clear(self):
        """Release every prepared plan; idempotent."""
        self._plans.clear()
        self._bytes = 0

    def project(self, aperture, frequencies, receivers, receiver_at,
                sample_rate):
        values = np.asarray(frequencies, dtype=float)
        plan = self._prepare(aperture, values)
        if plan.count != len(values):
            plan = _Plan("full", aperture=aperture, count=len(values))
        return _evaluate(plan, values, receivers, receiver_at, sample_rate)
@node_batch()
def project_aperture_diagonal_track(aperture, frequencies, receivers,
                                    receiver_at, sample_rate) -> np.ndarray:
    """Return frequency-aligned listener gains shaped (frequency, sample)."""
    values = _frequencies(frequencies)
    positions = _track_positions(receivers)
    _track_sampler(receiver_at, sample_rate)
    _require_live(aperture)
    if not len(values) or not len(positions):
        full = project_aperture_track(
            aperture, values, positions, receiver_at, sample_rate)
        flush_nodes()
        return np.diagonal(full, axis1=0, axis2=2).T
    return _ProjectionCache().project(
        aperture, values, positions, receiver_at, sample_rate)
