"""Compact inert friction gaps and aggregate adjacent measured substeps."""
from __future__ import annotations

from dataclasses import replace
import math

import numpy as np

from .automatic_contact_friction_motion import block_motion

_TIME_TOLERANCE_S = 1.0e-9


def validate_block_size(block_size):
    """Require an explicit positive integer aggregation width."""
    if isinstance(block_size, bool) or not isinstance(block_size, int):
        raise ValueError("substep friction block size must be an integer")
    if block_size <= 0:
        raise ValueError("substep friction block size must be positive")


def compact_substep_rows(rows, block_size):
    """Collapse exact zero-traction runs, then block only active rows."""
    validate_block_size(block_size)
    compressed = _compress_inert(rows)
    if block_size == 1:
        return compressed
    return _block_compressed(compressed, block_size)


def _block_compressed(rows, block_size):
    result, active = [], []
    for row in rows:
        if _inert(row):
            result.extend(_block_active(active, block_size))
            active = []
            result.append(row)
        else:
            active.append(row)
    result.extend(_block_active(active, block_size))
    return tuple(result)


def has_excitation(row):
    return row.power_w > 0. or any(row.tangential_force_world_n)


def _inert(row):
    return not has_excitation(row)


def _compress_inert(rows):
    result = []
    for row in rows:
        if _inert(row):
            _append_inert(result, row)
        else:
            result.append(row)
    return tuple(result)


def _append_inert(result, row):
    if result and _inert(result[-1]) and _contiguous(result[-1], row):
        result[-1] = _extend_inert(result[-1], row)
        return
    result.append(replace(
        row, power_w=0.0))


def _extend_inert(first, second):
    duration = second.end_s - first.start_s
    load = _row_sum((first, second), "normal_load_n")
    tangent = tuple(_row_sum((first, second), "tangential_force_world_n", axis)
                    for axis in range(3))
    slip = first.slip_distance_m + second.slip_distance_m
    return replace(
        first, end_s=second.end_s, power_w=0.0, normal_load_n=load / duration,
        tangential_force_world_n=tuple(value / duration for value in tangent),
        slip_speed_m_s=slip / duration, slip_distance_m=slip,
        **block_motion((first, second), duration))


def _contiguous(first, second):
    return math.isclose(first.end_s, second.start_s, rel_tol=0.0,
                        abs_tol=_TIME_TOLERANCE_S)


def _block_active(active, block_size):
    return tuple(_block_row(active[index:index + block_size])
                 for index in range(0, len(active), block_size))


def _block_row(group):
    from .automatic_contact_substep_friction import _project_tangent, _unit

    first, last = group[0], group[-1]
    duration = last.end_s - first.start_s
    load = _row_sum(group, "normal_load_n")
    work = _row_sum(group, "power_w")
    tangent = tuple(_row_sum(group, "tangential_force_world_n", axis)
                    for axis in range(3))
    slip = math.fsum(row.slip_distance_m for row in group)
    normal, position = _block_geometry(group, load, first, _unit)
    tangent = _project_tangent(tangent, normal)
    return replace(
        first, end_s=last.end_s, sample_time_s=first.start_s,
        power_w=work / duration, normal_load_n=load / duration,
        tangential_force_world_n=tuple(value / duration for value in tangent),
        slip_speed_m_s=_row_sum(group, "slip_speed_m_s") / duration,
        slip_distance_m=slip, normal_world=normal, position_world_m=position,
        **block_motion(group, duration))


def _row_sum(group, name, axis=None):
    values = (getattr(row, name) for row in group)
    if axis is not None:
        values = (value[axis] for value in values)
    return math.fsum(value * (row.end_s - row.start_s)
                     for row, value in zip(group, values))


def _block_geometry(group, load, first, unit):
    if load <= 0.0:
        return tuple(first.normal_world), tuple(first.position_world_m)
    weights = np.asarray([row.normal_load_n * (row.end_s - row.start_s)
                          for row in group])
    normals = np.asarray([row.normal_world for row in group])
    points = np.asarray([row.position_world_m for row in group])
    normal = unit(np.sum(normals * weights[:, None], axis=0))
    position = np.average(points, axis=0, weights=weights)
    return tuple(normal), tuple(position)
