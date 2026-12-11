"""Material-axis ordering for rectangular wood blocks."""
from __future__ import annotations

import math


def block_axes(dims_m, grain_axis=None):
    """Return L/R/T lengths and their physical x/y/z axis indices."""
    dimensions = _dimensions(dims_m)
    axes = (_legacy_axes(dimensions) if grain_axis is None
            else _explicit_axes(dimensions, grain_axis))
    return tuple(dimensions[axis] for axis in axes), axes


def _dimensions(dims_m):
    dimensions = tuple(float(value) for value in dims_m)
    valid = len(dimensions) == 3 and all(
        math.isfinite(value) and value > 0.0 for value in dimensions
    )
    if not valid:
        raise ValueError("A block needs three positive dimensions")
    return dimensions


def _legacy_axes(dimensions):
    return tuple(sorted(
        range(3), key=lambda axis: dimensions[axis], reverse=True,
    ))


def _explicit_axes(dimensions, grain_axis):
    if grain_axis not in (0, 1, 2):
        raise ValueError("grain_axis must be local x, y or z")
    remaining = sorted(
        (axis for axis in range(3) if axis != grain_axis),
        key=lambda axis: dimensions[axis], reverse=True,
    )
    return (grain_axis, *remaining)
