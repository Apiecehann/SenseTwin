"""The mode-shape vocabulary both compilers radiate through.

A graph element and the legacy body compiler describe the same radiating
surface with these functions, so a face has one shape definition.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.constants import PI

BENDING_ROOTS = {
    "clamped": np.array([4.730040744862704, 7.853204624095838,
                         10.995607838001671]),
    "free": np.array([4.730040744862704, 7.853204624095838,
                      10.995607838001671]),
    "simply_supported": np.array([PI, 2.0 * PI, 3.0 * PI]),
}
AXIAL_FACTOR = {"clamped": 4.0, "free": 2.0, "simply_supported": 2.0}
DISK_ROOTS = {
    "simply_supported": (4.98, 13.94),
    "clamped": (10.22, 21.26),
}
DISK_MEAN_SQUARE = {
    "simply_supported": (1.0/3.0, 1.0/5.0),
    "clamped": (1.0/5.0, 3.0/35.0),
}


def _clamped_shape(x: float, beta: float) -> float:
    """Clamped-clamped bending displacement at a normalized position."""
    b = beta * x
    denominator = math.sinh(beta) - math.sin(beta)
    if abs(denominator) < 1.0e-12:
        return math.sin(PI * x)
    sigma = (math.cosh(beta) - math.cos(beta)) / denominator
    return (math.cosh(b) - math.cos(b)
            - sigma * (math.sinh(b) - math.sin(b)))


def clamped_free_shape(x: float, beta: float) -> float:
    """Clamped-free bending displacement at a normalized position.

    Evaluated through ``exp(-beta)`` differences: ``cosh`` and ``sinh`` cancel
    at the free end, so the direct form loses the tip value to cancellation
    for a high root. The free end keeps a finite displacement here, which is
    what lets a cantilever normalize its aperture by the tip.
    """
    cosine, sine = math.cos(beta), math.sin(beta)
    numerator = math.cosh(beta) + cosine
    denominator = math.sinh(beta) + sine
    sigma = numerator / denominator
    one_minus = (denominator - numerator) / denominator
    one_plus = (denominator + numerator) / denominator
    b = beta * x
    return (0.5 * (one_minus * math.exp(b) + one_plus * math.exp(-b))
            + sigma * math.sin(b) - math.cos(b))


def _axial_clamped(x: float) -> float:
    return math.sin(PI * x / 2.0)


def _axial_free(x: float) -> float:
    return math.cos(PI * x)


AXIAL_SHAPES = {
    "clamped": _axial_clamped,
    "free": _axial_free,
    "simply_supported": _axial_free,
}


def _bending_shape(x: float, boundary: str, order: int) -> float:
    if boundary == "clamped":
        return _clamped_shape(x, BENDING_ROOTS[boundary][order])
    return math.sin((order + 1) * PI * x)


def beam_shape(x: float, boundary: str, basis: str, order: int) -> float:
    """Bending or axial displacement at a normalized beam position."""
    if basis == "axial":
        return AXIAL_SHAPES[boundary](x)
    return _bending_shape(x, boundary, order)


def _clamped_disk(index: int, x: float) -> float:
    base = (1.0 - x * x) ** 2
    return base if index == 0 else base * (1.0 - 4.0 * x * x)


def _simply_disk(index: int, x: float) -> float:
    if index == 0:
        return 1.0 - x * x
    return 1.0 - 5.0 * x * x + 4.0 * x ** 4


_DISK_SHAPES = {
    "clamped": _clamped_disk,
    "simply_supported": _simply_disk,
}


def disk_shape(index: int, radius_ratio: float, boundary: str) -> float:
    """Simply supported or clamped circular-plate radial shape."""
    x = min(max(radius_ratio, 0.0), 1.0)
    return _DISK_SHAPES[boundary](index, x)


def disk_mean_square(boundary: str, index: int) -> float:
    """Exact radial mean square under the disk area measure 2r dr."""
    return DISK_MEAN_SQUARE[boundary][index]


def beam_mean_square(boundary: str, basis: str) -> float:
    """Mean square of the selected beam shape under the axial measure."""
    if basis == "axial" or boundary != "clamped":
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
