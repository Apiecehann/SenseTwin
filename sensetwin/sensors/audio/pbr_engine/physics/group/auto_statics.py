"""Automatic statics: measured Newton loads without redistribution."""
from __future__ import annotations

import math

from ...core.contact_force import MeasuredContactPreload
from .model import GroupObjectError
from .statics import ContactLoad, ContactPoint, StaticSolution


def coherent_window(rows, event_time_s: float) -> tuple:
    """Require one complete, event-causal window for an automatic event."""
    values = tuple(rows)
    if not values:
        return ()
    first = values[0]
    for item in values:
        _same_window(item, first, event_time_s)
    return values


def _same_window(item, first, event_time_s: float) -> None:
    if (item.window_start_s != first.window_start_s
            or item.window_end_s != first.window_end_s):
        raise GroupObjectError(
            "Automatic pre-loads must share one coherent evidence window"
        )
    if item.window_end_s > event_time_s + 1.0e-12:
        raise GroupObjectError("An automatic pre-load window follows its event")


def auto_solution(pairs, measured, weights, applied, support_preloads,
                  grounded: bool) -> StaticSolution:
    """Use internal loads verbatim and diagnose only the external free body.

    ``applied`` contains authored boundary loads; support wrenches arrive
    separately. Internal contact forces enter neither external resultant.
    """
    rows = _contact_rows(pairs, measured)
    total = sum(row.load_n for row in rows)
    evaluated = not grounded
    residual = _residual(weights, applied, support_preloads)
    return StaticSolution(
        rows, total, False,
        residual if evaluated else (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0) if not evaluated else _moment(
            weights, applied, support_preloads),
        measured=True,
        residual_evaluated=evaluated,
    )


def _contact_rows(pairs, measured) -> tuple[ContactLoad, ...]:
    entries = _entries(pairs, measured)
    return tuple(_row(point, entries[_key(point)]) for point in pairs)


def _row(point: ContactPoint, measured) -> ContactLoad:
    return ContactLoad(point, measured.normal_force_n, True)


def _entries(pairs, measured):
    from .statics import GroupStaticsError

    entries = {}
    for item in measured:
        _add(entries, item)
    expected = {_key(point) for point in pairs}
    if set(entries) != expected:
        raise GroupStaticsError(
            "Automatic pre-loads must cover every active group contact"
        )
    _check_positions(pairs, entries)
    return entries


def _check_positions(pairs, entries) -> None:
    from .statics import GroupStaticsError

    for point in pairs:
        measured = entries[_key(point)]
        if math.dist(point.position_m, measured.position_m) > 1.0e-6:
            raise GroupStaticsError(
                "Automatic pre-load position differs from its contact"
            )


def _add(entries, item) -> None:
    _checked_type(item)
    key = _key(item)
    if key in entries:
        raise GroupStaticsError(
            "An automatic contact has duplicate measured pre-loads"
        )
    if item.normal_force_n <= 0.0:
        raise GroupStaticsError(
            "An automatic contact must carry positive compression"
        )
    entries[key] = item


def _checked_type(item) -> None:
    from .statics import GroupStaticsError

    if not isinstance(item, MeasuredContactPreload):
        raise GroupStaticsError(
            "automatic pre-loads must be MeasuredContactPreload values"
        )


def _key(value) -> tuple[str, str]:
    return tuple(sorted((value.port_a, value.port_b)))


def _residual(weights, applied, support_preloads):
    force = _sum_vectors(item.force_n for item in applied)
    force = _sum_vectors((force, *(item.force_n for item in support_preloads)))
    force[2] -= sum(item.weight_n for item in weights)
    return tuple(force)


def _moment(weights, applied, support_preloads):
    moments = [_cross(item.position_m, item.force_n) for item in applied]
    moments.extend(item.torque_nm for item in support_preloads)
    moments.extend(_cross(item.position_m, (0.0, 0.0, -item.weight_n))
                   for item in weights)
    return tuple(_sum_vectors(moments))


def _sum_vectors(values):
    rows = tuple(values)
    return [sum(row[index] for row in rows) for index in range(3)]


def _cross(position, force):
    return (
        position[1] * force[2] - position[2] * force[1],
        position[2] * force[0] - position[0] * force[2],
        position[0] * force[1] - position[1] * force[0],
    )
