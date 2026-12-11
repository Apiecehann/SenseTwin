"""Measured contact pre-loads and their static-balance diagnostics."""
from __future__ import annotations

import math

from ...core.contact_force import MeasuredContactPreload

_POSITION_TOLERANCE_M = 1.0e-6


def solve_measured(points, measured, weights, applied, friction):
    """Build a static solution directly from complete measured pre-loads."""
    from .friction import friction_diagnostic
    from .statics import GroupStaticsError, StaticSolution

    entries = _checked(points, measured, GroupStaticsError)
    rows, force, moment, diagnostics = _contact_resultants(
        points, entries, friction, friction_diagnostic, GroupStaticsError)
    total = sum(row.load_n for row in rows)
    residual = _force_residual(force, weights, applied)
    moment_residual = _add(moment, _negate(_external_moment(weights, applied)))
    slip = any(row.sliding for row in diagnostics)
    return StaticSolution(
        tuple(rows), total, slip, residual, moment_residual, True,
        friction=tuple(diagnostics),
    )


def _contact_resultants(points, entries, friction, diagnose, error):
    from .statics import ContactLoad

    rows = []
    diagnostics = []
    force = (0.0, 0.0, 0.0)
    moment = (0.0, 0.0, 0.0)
    for point in points:
        preload = entries[_key(point)]
        value, normal, torque = _oriented(preload, point, error)
        normal_force = _normal_force(value, normal, error)
        rows.append(ContactLoad(point, normal_force, True))
        diagnostics.append(diagnose(
            point.port_a, point.port_b, point.position_m,
            value, normal, normal_force, friction))
        force = _add(force, value)
        moment = _add(moment, _add(
            torque, _cross(point.position_m, value)))
    return rows, force, moment, diagnostics


def _force_residual(force, weights, applied):
    external = _sum_vectors(item.force_n for item in applied)
    external = _add(external, _sum_vectors(_weight(item) for item in weights))
    return _add(force, _negate(external))


def _external_moment(weights, applied):
    applied = _sum_vectors(
        _cross(item.position_m, item.force_n) for item in applied)
    gravity = _sum_vectors(
        _cross(item.position_m, _weight(item)) for item in weights)
    return _add(applied, gravity)


def _weight(item):
    return (0.0, 0.0, -item.weight_n)


def _negate(value):
    return tuple(-item for item in value)


def _sum_vectors(values):
    rows = tuple(values)
    return tuple(sum(row[index] for row in rows) for index in range(3))


def _add(left, right):
    return tuple(a + b for a, b in zip(left, right))


def _cross(position, force):
    x, y, z = position
    fx, fy, fz = force
    return (y * fz - z * fy, z * fx - x * fz, x * fy - y * fx)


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
    distance = math.dist(preload.position_m, point.position_m)
    if distance > _POSITION_TOLERANCE_M:
        raise error("Measured pre-load position differs from its contact")
    if preload.pair == (point.port_a, point.port_b):
        return preload.force_n, preload.normal, preload.torque_nm
    return (tuple(-item for item in preload.force_n),
            tuple(-item for item in preload.normal),
            tuple(-item for item in preload.torque_nm))


def _normal_force(force, normal, error):
    value = sum(item * direction
                for item, direction in zip(force, normal))
    if not math.isfinite(value) or value <= 0.0:
        raise error("A measured contact must carry positive compression")
    return value
