"""Bind original automatic friction rows before continuous projection."""

from bisect import bisect_left, bisect_right
import math
from types import SimpleNamespace

import numpy as np

from .automatic_contact_point_io import expected_steps
from .automatic_contact_points import POINT_IDS, validate_increment
from .automatic_contact_solve import with_solves
from .pbr_engine.core.contact_work import impulse_work_j
from .pbr_engine.core.point_binding import (
    Binding, BoundPoint, Column, Lifecycle, OriginalRow, PairClaim, Step,
)


class BindingCursor:
    """Retain only the previous control endpoint across core windows."""

    def __init__(self):
        self.previous = None

    def bind(self, batches, rows, manifest):
        bindings = bind_window(batches, rows, manifest, self.previous)
        if bindings:
            last = batches[-1]
            self.previous = SimpleNamespace(
                sample_index=last.sample_index, time_s=last.time_s,
                capture_sequence=last.capture_sequence)
        return bindings


def bind_window(batches, rows, manifest, previous=None):
    """Bind only core captures, before projecting or localizing sources."""
    if previous is None and _absent(batches, manifest):
        return ()
    groups = _partition(batches, rows)
    result = []
    for batch, group in zip(batches, groups, strict=True):
        result.append(_bind(batch, group, previous))
        previous = batch
    return tuple(result)


def _absent(batches, manifest):
    return "point_stream" not in manifest and not any(
        getattr(b, "contact_points", None) is not None for b in batches)


def _partition(batches, rows):
    ends = tuple(b.time_s for b in batches)
    groups = [[] for _ in batches]
    for row in rows:
        index = bisect_right(ends, row.start_s + 1e-12)
        _check_interval(batches, index, row)
        groups[index].append(row)
    return groups


def _check_interval(batches, index, row):
    if index == len(batches):
        raise ValueError("friction starts outside capture")
    batch = batches[index]
    start = batch.time_s - batch.duration_s
    if min(row.start_s - start, batch.time_s - row.end_s) < -1e-9:
        raise ValueError("friction crosses capture boundary")


def _bind(batch, rows, previous):
    if getattr(batch, "contact_points", None) is None:
        raise ValueError("missing contact_points, recapture required")
    start = batch.time_s - batch.duration_s
    index = batch.sample_index
    if previous is not None:
        index = previous.sample_index + 1
        start = previous.time_s
    return bind_increment(
        batch, rows, sample_index=index, start_s=start,
        substeps=expected_steps(batch, previous),
        funding_interval=(start, batch.time_s))


def bind_increment(batch, rows, *, sample_index, start_s, substeps,
                   funding_interval):
    """Join one capture's absolute rows to whole measured substeps."""
    validate_increment(batch, sample_index=sample_index, start_s=start_s,
                       substeps=substeps)
    data = batch.contact_points
    counts = data["point_count"]
    if not np.array_equal(data.get("captured_counts", counts), counts):
        raise ValueError("point count disagrees with capture")
    edges = (start_s, *map(float, data["substep_time_s"]))
    funding = _span(edges, *funding_interval)
    keys = _point_keys(batch, counts)
    measured = _measured(batch, edges, keys)
    owners = {}
    originals = tuple(map(_original, rows))
    lifecycle = tuple(_claim(row, edges, owners, measured)
                      for row in originals)
    if owners.keys() - set(keys):
        raise ValueError("missing point for occupied shape pair")
    work = impulse_work_j(data)
    points = tuple(_point(data, i, key, work, owners, funding)
                   for i, key in enumerate(keys))
    clock = tuple(_clock(counts, edges, points))
    columns = tuple(_freeze(k, v) for k, v in data.items())
    return with_solves(Binding(
        sample_index, batch.capture_sequence, columns, clock,
        lifecycle, originals))


def _original(row):
    if isinstance(row, PairClaim):
        return row
    return OriginalRow(
        row.world, row.source_id, row.segment_id, row.start_s, row.end_s,
        row.occupied, row.power_w, row.sample_time_s,
        tuple(map(tuple, row.shape_pairs)), row.shape0, row.shape1,
        row.port_a, row.port_b,
        tuple(row.member_a_poses_xyzw), tuple(row.member_b_poses_xyzw))


def _freeze(name, array):
    if array.dtype.hasobject:
        raise ValueError("expected numeric contact column")
    return Column(name, array.dtype.str, array.shape, array.tobytes())


def _clock(counts, edges, points):
    first = 0
    for index, count in enumerate(counts):
        stop = first + int(count)
        yield Step(index, edges[index], edges[index + 1], points[first:stop])
        first = stop


def _edge(edges, time):
    index = bisect_left(edges, time - 1e-9)
    if bisect_right(edges, time + 1e-9) != index + 1:
        raise ValueError("missing or ambiguous substep boundary")
    return index


def _span(edges, start, end):
    first, stop = _edge(edges, start), _edge(edges, end)
    if first > stop:
        raise ValueError("reversed interval")
    return range(first, stop)


def _point_keys(batch, counts):
    steps = np.repeat(np.arange(len(counts)), counts)
    return tuple(_keys(batch, batch.contact_points, steps))


def _keys(batch, data, steps):
    columns = (data[name].ravel() for name in POINT_IDS)
    for step, *values in zip(steps, *columns, strict=True):
        world, a, b, first, second = map(int, values)
        _endpoint(batch, world, a, first)
        _endpoint(batch, world, b, second)
        yield int(step), world, _pair(a, b)


def _endpoint(batch, world, shape, body):
    if batch.shape_body.get(shape) != body:
        raise ValueError("inconsistent shape and body")
    _world(batch, world, shape, body)


def _world(batch, world, shape, body):
    if batch.shape_world.get(shape) not in (-1, world):
        raise ValueError("inconsistent shape world")
    if body != -1 and batch.body_world.get(body) != world:
        raise ValueError("inconsistent body world")


def _pair(a, b):
    if a == b:
        raise ValueError("identical shapes")
    return min(a, b), max(a, b)


def _measured(batch, edges, keys):
    pairs = batch.substep_forces
    if pairs is None:
        return None
    measured = set(_pair_timeline(batch, pairs, edges))
    if len(measured) != pairs["substep_index"].size:
        raise ValueError("duplicate measured pair")
    _coverage(batch.contact_points, keys, measured)
    return measured


def _pair_timeline(batch, pairs, edges):
    steps = pairs["substep_index"].ravel()
    times = pairs["substep_time_s"].ravel()
    for key, end in zip(_keys(batch, pairs, steps), times, strict=True):
        if _edge(edges, end) != key[0] + 1 or key[0] < 0:
            raise ValueError("measured pair clock mismatch")
        yield key


def _coverage(data, keys, measured):
    if measured.difference(keys):
        raise ValueError("missing point for measured pair")
    _loaded(data, keys, measured)


def _loaded(data, keys, measured):
    loaded = np.any(data["force_on_body0_world_n"] != 0, axis=1)
    loaded |= np.any(data["torque_on_body0_contact_nm"] != 0, axis=1)
    if any(keys[i] not in measured for i in np.flatnonzero(loaded)):
        raise ValueError("loaded point without measured pair")


def _claim(row, edges, owners, measured):
    life = Lifecycle(row.world, row.source_id, row.segment_id,
                     row.start_s, row.end_s, row.occupied, row.power_w)
    _validate_row(life)
    if not row.occupied:
        return life
    pairs = _pairs(row)
    for step in _occupied_span(row, edges):
        _assign(step, life, pairs, owners, measured)
    return life


def _occupied_span(row, edges):
    span = _span(edges, row.start_s, row.end_s)
    if not span:
        raise ValueError("empty occupied interval")
    return span


def _validate_row(row):
    if not row.source_id or not row.segment_id:
        raise ValueError("missing lifecycle identity")
    if not row.start_s < row.end_s:
        raise ValueError("invalid friction interval")
    _power(row)


def _power(row):
    if not 0 <= row.power_w < math.inf:
        raise ValueError("invalid power")
    if not row.occupied and row.power_w:
        raise ValueError("powered lifecycle gap")


def _pairs(row):
    raw = row.shape_pairs or ((row.shape0, row.shape1),)
    pairs = {_pair(*pair) for pair in raw}
    if len(pairs) != len(raw):
        raise ValueError("duplicate shape claim")
    return pairs


def _assign(step, life, pairs, owners, measured):
    keys = {(step, life.world, pair) for pair in pairs}
    if measured is not None:
        keys.intersection_update(measured)
    _reserve(keys, life, owners)


def _reserve(keys, life, owners):
    if not keys:
        raise ValueError("missing occupied pair evidence")
    if not keys.isdisjoint(owners):
        raise ValueError("ambiguous point ownership")
    owners.update(dict.fromkeys(keys, life))


def _point(data, i, key, work, owners, funding):
    step, world, _ = key
    shapes = int(data["shape0"][i]), int(data["shape1"][i])
    bodies = int(data["body0"][i]), int(data["body1"][i])
    owner = owners.get(key)
    status = _status(owner, step in funding)
    return BoundPoint(i, world, shapes, bodies, tuple(map(float, work[i])),
                      owner, status)


def _status(owner, current):
    if not current:
        return "context"
    return _current_status(owner)


def _current_status(owner):
    if owner is None:
        return "ignored"
    return "active" if owner.power_w else "zero_power"
