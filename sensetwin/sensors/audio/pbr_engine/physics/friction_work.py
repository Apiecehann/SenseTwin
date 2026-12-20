"""Measured coverage for one isolated two-body friction event."""
import math

import numpy as np

from ..core.constants import SR


def validate_segment(event, source, count):
    """Check coverage without requiring rigid motion for diagnostics."""
    _require_event(event, source)
    points = event.points
    stops = _sample_stops(points, event.start_s, count)
    counts = points["point_count"]
    if counts.shape != stops.shape or np.any(counts < 0):
        raise ValueError("invalid friction point counts")
    _require_contiguous(counts)
    n = int(counts.sum())
    if n != len(points["world"]):
        raise ValueError("friction points do not cover clock")
    _loads(points, n)


def _loads(points, n):
    for key in ("force_on_body0_world_n", "torque_on_body0_contact_nm",
                "normal_a_to_b"):
        _vector(points[key], n)
    if np.any(np.linalg.norm(points["normal_a_to_b"], axis=1) == 0.):
        raise ValueError("invalid contact normal")


def _vector(value, n):
    if value.shape != (n, 3) or not np.isfinite(value).all():
        raise ValueError("invalid point vector")


def _require_contiguous(counts):
    live = np.flatnonzero(counts)
    if not len(live) or np.any(np.diff(live) != 1):
        raise ValueError("expected one contiguous contact event")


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
