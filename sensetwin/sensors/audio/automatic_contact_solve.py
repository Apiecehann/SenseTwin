"""Carry verified MJWarp ownership through the point increment."""
from collections import defaultdict
from dataclasses import replace
from hashlib import sha256

import numpy as np

from .pbr_engine.core.point_binding import CoupledSolve
from .automatic_contact_faces import faces, validate


def seal(data):
    """Seal ordered evidence once, after the runtime binds the clock."""
    if "solve_sequence" in data:
        data["solve_checksum"] = _checksum(data)


def _checksum(data):
    digest = sha256()
    fields = data.keys() - {"solve_checksum", "captured_counts"}
    if "body_pose_pre" not in data and np.all(data["solve_sequence"] == -1):
        fields = {"solve_sequence", "solver_row"}
    for name in sorted(fields):
        column = data[name]
        digest.update(repr((name, column.dtype.str, column.shape)).encode())
        digest.update(column.tobytes())
    return np.frombuffer(digest.digest(), np.uint8)


def validate_solve(data, count):
    validate(data, count)
    fields = {"solver_row", "solve_sequence", "solve_checksum"}
    if fields.isdisjoint(data):
        return
    if fields.difference(data):
        raise ValueError("missing solve evidence")
    _layout(data, count)
    _order(data)
    _sequence(data)
    _integrity(data)


def _integrity(data):
    if not np.array_equal(data["solve_checksum"], _checksum(data)):
        raise ValueError("inconsistent solve evidence")


def _layout(data, count):
    _column(data["solver_row"], count, np.int32)
    _column(data["solve_sequence"], count, np.int32)
    _column(data["solve_checksum"], 32, np.uint8)


def _column(array, size, dtype):
    if not isinstance(array, np.ndarray):
        raise ValueError("invalid solve evidence")
    if array.shape != (size,) or array.dtype != dtype:
        raise ValueError("invalid solve column")


def _order(data):
    rows = data["solver_row"]
    if np.any(rows < 0):
        raise ValueError("invalid solver row")
    counts = data["point_count"]
    steps = np.repeat(data["substep_index"], counts)
    if np.any((np.diff(steps) == 0) & (np.diff(rows) <= 0)):
        raise ValueError("duplicate or unordered solver rows")


def _sequence(data):
    seq = data["solve_sequence"]
    verified = seq != -1
    if np.any(seq[verified] <= 0):
        raise ValueError("invalid solve sequence")
    counts = data["point_count"]
    ids = data["sequence"] - len(counts) + 1 + data["substep_index"]
    if np.any(seq[verified] != np.repeat(ids, counts)[verified]):
        raise ValueError("mixed solve sequences")


def loaded_points(data):
    force = np.any(data["force_on_body0_world_n"] != 0, axis=1)
    torque = np.any(data["torque_on_body0_contact_nm"] != 0, axis=1)
    return force | torque


def with_solves(binding):
    data = binding.contact_points()
    if "solve_checksum" not in data:
        return binding
    proximity = (data["solve_sequence"] == -1) & ~loaded_points(data)
    clock = tuple(_step(binding, step, data, proximity)
                  for step in binding.clock)
    return replace(binding, clock=clock)


def _participants(step, sequence, proximity):
    verified = {p.interaction for p in step.points
                if p.participates and sequence[p.ordinal] > 0}
    for point in step.points:
        if proximity[point.ordinal] and point.interaction in verified:
            point = replace(point, status="ignored")
        yield point


def _step(binding, step, data, proximity):
    points = tuple(_participants(step, data["solve_sequence"], proximity))
    step = replace(step, points=points)
    groups = defaultdict(list)
    for point in step.points:
        if point.participates:
            groups[point.interaction].append(point)
    solves = tuple(_solves(binding, step, groups, data))
    return replace(step, coupled_solves=solves, faces=faces(data, solves))


def _solves(binding, step, groups, data):
    seq = data["solve_sequence"]
    for key, points in groups.items():
        ids = {int(seq[p.ordinal]) for p in points}
        if len(ids) == 1 and -1 not in ids:
            yield _claim(binding, step, key, points, ids.pop(), data)


def _claim(binding, step, key, points, sequence, data):
    sample, capture = binding.sample_index, binding.capture_sequence
    index = step.substep_index
    world, (a, b) = key
    stamp = data["solve_checksum"].tobytes().hex()
    identity = (f"mjwarp:{sample}:{capture}:{index}:{sequence}:"
                f"{world}:{a}:{b}:{stamp}")
    return CoupledSolve(sample, capture, index, step.start_s, step.end_s,
                        key, tuple(points), identity)
