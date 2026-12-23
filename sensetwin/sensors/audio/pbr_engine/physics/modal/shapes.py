"""The mode-shape vocabulary both compilers radiate through.

A graph element and the legacy body compiler describe the same radiating
surface with these functions, so a face has one shape definition.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.constants import PI

from .beam import root, shape
from .supported_disk import disk_shape, disk_mean_square  # noqa: F401

AXIAL_FACTOR = {"clamped": 4.0, "free": 2.0, "simply_supported": 2.0}


def clamped_free_shape(x: float, beta: float) -> float:
    return shape(x, beta, "cantilever")


def _bending_shape(x: float, boundary: str, order: int) -> float:
    if boundary == "simply_supported":
        return math.sin((order + 1) * PI * x)
    return shape(x, root(boundary, order), boundary)


def beam_shape(x: float, boundary: str, basis: str, order: int) -> float:
    """Bending or axial displacement at a normalized beam position."""
    if basis != "axial":
        return _bending_shape(x, boundary, order)
    if boundary == "clamped":
        return math.sin((order + .5) * PI * x)
    return math.cos((order + 1) * PI * x)


def beam_mean_square(boundary: str, basis: str) -> float:
    """Mean square of the selected beam shape under the axial measure."""
    if basis == "axial" or boundary == "simply_supported":
        return 0.5
    return 1.0


def cosine_shape(order: int, position, span: float):
    """Half-wave envelope of a free-ended or tread-like member."""
    return np.cos((order + 0.5) * PI * position / span)


def plate_shape(dims, clamped, points, m, n):
    """Simply supported or clamped rectangular-panel mode shape."""
    uv = np.clip(.5 + points[:, :2]/np.asarray(dims[:2]), 0., 1.)
    if clamped:
        return (np.sin(PI*uv[:, 0])*np.sin(m*PI*uv[:, 0])
                * np.sin(PI*uv[:, 1])*np.sin(n*PI*uv[:, 1]))
    return np.sin(m*PI*uv[:, 0])*np.sin(n*PI*uv[:, 1])
