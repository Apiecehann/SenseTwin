"""One shape value per face kind, shared by the aperture and the pickup.

The pickup of a coherent mode is the same shape the aperture integrates,
evaluated at the contact. A finite contact averages the shape over its patch
instead of sampling one point; the patch factor is analytic for the panel,
cylinder and cosine families.
"""
from __future__ import annotations

import math

import numpy as np

from ..core.constants import PI
from .disk_aperture import rigid_value
from .modal.shapes import beam_shape, cosine_shape, disk_shape, plate_shape
from .modal.shell import cap_lobe, shell_lobe


def _panel_value(face, point, radius: float) -> float:
    order = face.order or (1, 1)
    m, n = int(order[0]), int(order[1]) if len(order) > 1 else 1
    clamped = face.boundary == "clamped"
    value = float(plate_shape(face.dims, clamped,
                              np.asarray([point], dtype=float), m, n)[0])
    if radius > 0.0:
        value *= (math.sin(PI * m * radius / face.dims[0])
                  / (PI * m * radius / face.dims[0]))
        value *= (math.sin(PI * n * radius / face.dims[1])
                  / (PI * n * radius / face.dims[1]))
    return value


def _patch(face, radius, n, axial, value):
    if radius > 0.0:
        value *= np.sinc(n * radius / (math.pi * face.dims[0]))
        if axial:
            value *= np.sinc(radius / face.dims[1])
    return value


def _order(face):
    return int(face.order[0]) if face.order else 0


def _wall_value(face, point, radius: float) -> float:
    order = face.order or (2, 0)
    n, axial = int(order[0]), bool(order[1])
    radial = math.hypot(point[0], point[1])
    # A contact away from the wall does not drive the wall mode; a floor
    # centre is not a point on the cylindrical surface.
    if abs(radial - face.dims[0]) > max(radius, 0.25 * face.dims[0]):
        return 0.0
    value = float(shell_lobe(n, axial, face.dims[1],
                             np.asarray([point], dtype=float))[0])
    return _patch(face, radius, n, axial, value)


def _cap_value(face, point, radius: float) -> float:
    order = face.order or (0, 0)
    n, axial = int(order[0]), bool(order[1])
    value = float(cap_lobe(n, axial, face.dims[0], face.dims[1],
                           np.asarray([point], dtype=float))[0])
    return _patch(face, radius, n, axial, value)


def _disk_value(face, point, radius: float) -> float:
    # A floor contact lies on the disk plane; a wall contact does not.
    if abs(point[2]) > 0.25 * face.dims[0]:
        return 0.0
    index = _order(face)
    ratio = math.hypot(point[0], point[1]) / face.dims[0]
    value = float(disk_shape(index, ratio, face.boundary))
    if radius > 0.0:
        # The radial shape is smooth over a contact patch this small.
        value *= np.sinc(radius / face.dims[0])
    return value


def _cosine_value(face, point, radius: float) -> float:
    order = _order(face)
    length = face.dims[0]
    if face.kind == "cosine_rod":
        position = 0.5 + point[0] / length
        value = float(cosine_shape(order, position, 1.0))
    else:
        position = point[0] + length / 2.0
        value = float(cosine_shape(order, position, length))
    if radius > 0.0:
        value *= np.sinc((order + 0.5) * radius / length)
    return value


def _block_value(face, point, radius: float) -> float:
    order = _order(face)
    length = face.dims[0]
    value = math.cos((order + 0.5) * PI * point[0] / length)
    if radius > 0.0:
        value *= np.sinc((order + 0.5) * radius / length)
    return float(value)


def _torsion_value(face, point, radius: float) -> float:
    """A torsional warp: bilinear normal velocity on one side face.

    The peak of the warp is one, so the value is the normalized product of
    the two in-plane coordinates. A cylinder's torsion gives a tangential
    surface motion, so its warp is zero here by the shape, not by a flag.
    """
    axis = face.axis
    first = (axis + 1) % 3
    second = (axis + 2) % 3
    first_value = point[first] / (face.dims[first] / 2.0)
    second_value = point[second] / (face.dims[second] / 2.0)
    return float(first_value * second_value)


def _sphere_value(face, point, radius: float) -> float:
    if len(face.order) == 2:
        from .modal.sphere import normal_shape
        return normal_shape(face.order[1], np.asarray(point) / face.dims[0])
    order = _order(face)
    norm = math.sqrt(point[0] ** 2 + point[1] ** 2 + point[2] ** 2)
    cosine = point[2] / norm if norm > 0.0 else 1.0
    return float(np.polynomial.legendre.legval(
        float(np.clip(cosine, -1.0, 1.0)), [0.0] * order + [1.0]))


def _tilt_value(face, point, radius: float) -> float:
    axis = face.axis
    return float(np.clip(
        2.0 * (0.5 + point[axis] / face.dims[axis]) - 1.0, -1.0, 1.0))


def _beam_value(face, point, radius: float) -> float:
    order = _order(face)
    position = 0.5 + point[0] / face.dims[0]
    return float(beam_shape(position, face.boundary, face.basis, order))


_VALUE = {
    "panel": _panel_value,
    "wall": _wall_value,
    "cap": _cap_value,
    "disk": _disk_value,
    "rigid_disk": rigid_value,
    "cosine_rod": _cosine_value,
    "cosine_tread": _cosine_value,
    "block": _block_value,
    "torsion": _torsion_value,
    "sphere": _sphere_value,
    "tilt": _tilt_value,
    "beam": _beam_value,
}


def value(face, point, radius: float = 0.0) -> float:
    """The face's mode shape at a contact point, patch-averaged."""
    handler = _VALUE.get(face.kind)
    return float(handler(face, point, radius)) if handler else 1.0
