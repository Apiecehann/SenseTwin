"""Discrete work available to one isolated two-body friction event."""
import math

import numpy as np

from ..core.constants import SR
from ..core.contact_work import impulse_work_j


def friction_prefixes(event, source, count):
    """Return aligned sample stops and net cumulative available joules."""
    _require_event(event, source)
    points = event.points
    stops = _sample_stops(points, event.start_s, count)
    _require_contiguous(points["point_count"])
    work = impulse_work_j(points)
    offsets = np.cumsum(points["point_count"])
    if len(work) != offsets[-1] or len(offsets) != len(stops):
        raise ValueError("point work does not cover clock")
    steps = np.split(work, offsets[:-1])
    limits = np.cumsum([_available(step) for step in steps])
    if not np.isfinite(limits).all():
        raise ValueError("non-finite friction work")
    return stops, limits


def _require_contiguous(counts):
    live = np.flatnonzero(counts)
    if not len(live) or np.any(np.diff(live) != 1):
        raise ValueError("expected one contiguous contact event")


def _available(step):
    normal = math.fsum(step[:, 0])
    friction = math.fsum(step[:, 1:].flat)
    return -friction - max(0.0, normal)


def _require_event(event, source):
    if (event.source_id, event.segment_id) != (
            source.source_id, source.segment_id):
        raise ValueError("wrong friction segment")
    if not math.isclose(event.start_s, source.time_origin_s,
                        rel_tol=0, abs_tol=1e-10):
        raise ValueError("wrong friction time origin")
    _require_pair(event.points, event.world, event.shapes)


def _require_pair(points, world, shapes):
    if np.any(points["world"] != world):
        raise ValueError("wrong friction world")
    columns = np.column_stack((points["shape0"], points["shape1"]))
    if np.any(np.sort(columns, axis=1) != sorted(shapes)):
        raise ValueError("wrong friction shape pair")
    _require_bodies(points, columns)


def _require_bodies(points, columns):
    bodies = np.column_stack((points["body0"], points["body1"]))
    oriented = np.take_along_axis(bodies, np.argsort(columns), axis=1)
    if np.any(oriented != oriented[:1]) or np.any(np.diff(bodies) == 0):
        raise ValueError("inconsistent friction bodies")


def _sample_stops(points, origin, count):
    ends = points["substep_time_s"] - origin
    if not np.allclose(ends, np.cumsum(points["duration_s"]),
                       rtol=0, atol=1e-10):
        raise ValueError("friction clock mismatch")
    stops = np.rint(ends * SR).astype(np.int64)
    _check_stops(stops, ends, count)
    return stops


def _check_stops(stops, ends, count):
    if not len(stops) or np.any(np.diff(stops, prepend=0) <= 0):
        raise ValueError("invalid friction boundaries")
    if stops[-1] != count or np.any(abs(stops / SR - ends) > 1e-10):
        raise ValueError("expected sample-aligned friction coverage")
