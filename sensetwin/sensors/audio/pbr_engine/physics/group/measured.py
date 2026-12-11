"""Measured contact pre-loads and their static-balance diagnostics."""
from __future__ import annotations

import math

from ...core.contact_force import MeasuredContactPreload

_POSITION_TOLERANCE_M = 1.0e-6


def solve_measured(points, measured, total_n, centre_m, applied, friction):
    """Build a static solution directly from complete measured pre-loads."""
    from .statics import ContactLoad, GroupStaticsError, StaticSolution

    entries = _checked(points, measured, GroupStaticsError)
    rows = []
    tangential = [0.0, 0.0]
    moment_x = 0.0
    moment_y = 0.0
    for point in points:
        preload = entries[_key(point)]
        force, normal = _oriented(preload, point, GroupStaticsError)
        normal_force = _normal_force(force, normal, GroupStaticsError)
        rows.append(ContactLoad(point, normal_force, True))
        tangent = tuple(item - normal_force * direction
                        for item, direction in zip(force, normal))
        tangential[0] += tangent[0]
        tangential[1] += tangent[1]
        moment_x += normal_force * (point.position_m[1] - centre_m[1])
        moment_y -= normal_force * (point.position_m[0] - centre_m[0])
    total = sum(row.load_n for row in rows)
    known_horizontal = _known_horizontal(applied)
    residual = (
        tangential[0] - known_horizontal[0],
        tangential[1] - known_horizontal[1],
        total - total_n,
    )
    slip = math.hypot(*tangential) > friction * total
    return StaticSolution(
        tuple(rows), total, slip, residual,
        (moment_x, moment_y, 0.0), True,
    )


def _checked(points, measured, error):
    entries = {}
    for preload in measured:
        _add_entry(entries, preload, error)
    expected = {_key(point) for point in points}
    if set(entries) != expected:
        raise error("Measured pre-loads must cover every group contact")
    return entries


def _add_entry(entries, preload, error):
    if not isinstance(preload, MeasuredContactPreload):
        raise error("measured pre-loads must be MeasuredContactPreload")
    key = _key(preload)
    if key in entries:
        raise error("A contact pair has duplicate measured pre-loads")
    entries[key] = preload


def _key(value):
    return tuple(sorted((value.port_a, value.port_b)))


def _oriented(preload, point, error):
    if math.dist(preload.position_m, point.position_m) > _POSITION_TOLERANCE_M:
        raise error("Measured pre-load position differs from its contact")
    if preload.pair == (point.port_a, point.port_b):
        return preload.force_n, preload.normal
    return (tuple(-item for item in preload.force_n),
            tuple(-item for item in preload.normal))


def _normal_force(force, normal, error):
    value = sum(item * direction
                for item, direction in zip(force, normal))
    if not math.isfinite(value) or value <= 0.0:
        raise error("A measured contact must carry positive compression")
    return value


def _known_horizontal(applied):
    horizontal = [0.0, 0.0]
    for item in applied:
        horizontal[0] += item.force_n[0]
        horizontal[1] += item.force_n[1]
    return horizontal
