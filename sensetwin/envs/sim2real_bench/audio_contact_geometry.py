"""Canonicalize raw Newton contact rows for the Bench observer."""

import numpy as np

from .audio_contact_history import (
    contact_motion as _contact_motion,
    rotate as _rotate,
    unit as _unit,
)


def _canonical_contact(row, first, second, body, poses, twists, com,
                       contacts):
    pair = _canonical_bodies(
        row, first, second, body, poses, twists, contacts,
    )
    if pair is None:
        return None
    body_a, body_b, reverse = pair
    return _body_contact(
        row, body_a, body_b, reverse, poses, twists, com, contacts,
    )


def _canonical_bodies(row, first, second, body, poses, twists, contacts):
    endpoints = _contact_endpoints(
        int(contacts["rigid_contact_shape0"][row]),
        int(contacts["rigid_contact_shape1"][row]), first, second,
    )
    if endpoints is None:
        return None
    bodies = _valid_endpoints(*endpoints[:2], body, poses, twists)
    if bodies is None:
        return None
    return *bodies, endpoints[2]


def _body_contact(row, body_a, body_b, reverse, poses, twists, com,
                  contacts):
    geometry = _contact_geometry(row, body_a, body_b, poses, contacts)
    if geometry is None:
        return None
    geometry = _canonical_geometry(geometry, reverse, body_a, body_b)
    motion = _contact_motion(geometry, poses, twists, com)
    if motion is None:
        return None
    normal, point_a, point_b, load, body_a, body_b = geometry
    rolling = np.linalg.norm(twists[body_a, 3:] - twists[body_b, 3:])
    return point_a, point_b, normal, load, *motion, body_a, body_b, rolling


def _canonical_geometry(geometry, reverse, body_a, body_b):
    normal, point_a, point_b, load = geometry
    if reverse:
        return -normal, point_b, point_a, load, body_b, body_a
    return normal, point_a, point_b, load, body_a, body_b


def _contact_endpoints(a, b, first, second):
    forward = a in first and b in second
    reverse = a in second and b in first
    if forward == reverse:
        return None
    return a, b, reverse


def _valid_endpoints(body_a, body_b, body, poses, twists):
    first, second = _body_index(body_a, body), _body_index(body_b, body)
    valid = (0 <= first < len(poses) and 0 <= second < len(poses))
    valid = valid and 0 <= first < len(twists) and 0 <= second < len(twists)
    return (first, second) if valid else None


def _body_index(index, body):
    return int(body[index]) if 0 <= index < len(body) else -1


def _contact_geometry(row, body_a, body_b, poses, contacts):
    normal = _unit(contacts["rigid_contact_normal"][row])
    point_a = _world_point(body_a, contacts["rigid_contact_point0"][row],
                           poses)
    point_b = _world_point(body_b, contacts["rigid_contact_point1"][row],
                           poses)
    if any(value is None for value in (normal, point_a, point_b)):
        return None
    load = abs(float(np.dot(contacts["force"][row, :3], normal)))
    if not np.isfinite(load):
        return None
    return normal, point_a, point_b, load


def _world_point(body: int, local: np.ndarray, poses: np.ndarray):
    quaternion = _unit(poses[body, 3:7])
    local = np.asarray(local, dtype=np.float64)
    if quaternion is None or not np.isfinite(local).all():
        return None
    return poses[body, :3] + _rotate(quaternion, local)
