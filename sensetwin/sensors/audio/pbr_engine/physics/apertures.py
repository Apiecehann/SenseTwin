"""Aperture builders for every radiating face kind.

A builder turns a face and its modal rows into the one Rayleigh aperture the
gain stage evaluates. The shape functions live in ``modal.shapes`` and
``modal/shell`` so the aperture and the pickup read the same surface.
"""
from __future__ import annotations

import math

import numpy as np

from ..core.constants import PI
from .modal.shapes import beam_shape, cosine_shape, disk_shape, plate_shape
from .modal.shell import cap_lobe, shell_lobe
from .radiation import (
    CircularPlateAperture,
    PlateAperture,
    SurfaceAperture,
    _quadrature_order,
    cylinder_surface,
    sphere_surface,
    spherical_cap_surface,
)
from .sided_kernel import sides_for


def _plate_rows(rows):
    """Aperture rows for a rectangular face."""
    return [(order[0] if order else 0,
             order[1] if len(order) > 1 else 0,
             frequency, mass) for order, frequency, mass in rows]


def _panel(face, rows):
    clamped = face.boundary == "clamped"
    return PlateAperture(
        face.dims, _plate_rows(rows),
        lambda points, m, n: plate_shape(
            face.dims, clamped, points, m, n),
        receiver=face.receiver, sides=sides_for(face.back),
        position=face.position, normal=face.normal,
    )


def _piston(face, rows):
    return PlateAperture(
        face.dims, _plate_rows(rows),
        lambda points, m, n: np.ones(len(points)),
        receiver=face.receiver, sides=sides_for(face.back),
        position=face.position, normal=face.normal,
    )


def _tilt(face, rows):
    def shape(points, m, n):
        u = np.clip(0.5 + points[:, face.axis]
                    / face.dims[face.axis], 0.0, 1.0)
        return 2.0 * u - 1.0

    return PlateAperture(
        face.dims, _plate_rows(rows), shape,
        receiver=face.receiver, sides=sides_for(face.back),
        position=face.position, normal=face.normal,
    )


def _cosine_rod(face, rows):
    length = face.dims[0]

    def shape(points, order, _):
        u = np.clip(0.5 + points[:, 0] / length, 0.0, 1.0)
        return cosine_shape(order, u, 1.0)

    return PlateAperture(face.dims, _plate_rows(rows), shape)


def _cosine_tread(face, rows):
    length = face.dims[0]

    def shape(points, order, _):
        return cosine_shape(order, points[:, 0] + length / 2.0, length)

    return PlateAperture(face.dims, _plate_rows(rows), shape,
                         sides=sides_for(face.back))


def _beam(face, rows):
    length = face.dims[0]

    def shape(points, order, _):
        x = np.clip(0.5 + points[:, 0] / length, 0.0, 1.0)
        return np.asarray([
            beam_shape(float(value), face.boundary, face.basis, order)
            for value in x
        ])

    return PlateAperture(face.dims, _plate_rows(rows), shape)


def _disk(face, rows):
    orders = [order[0] for order, _, _ in rows]
    table = [(frequency, mass) for _, frequency, mass in rows]
    return CircularPlateAperture(
        face.dims[0], table,
        lambda index, ratio: disk_shape(orders[index], ratio,
                                        face.boundary),
    )


def _disk_piston(face, rows):
    table = [(frequency, mass) for _, frequency, mass in rows]
    return CircularPlateAperture(
        face.dims[0], table, lambda index, ratio: 1.0,
    )


def _surface(face, rows, nodes, weights):
    orders = [order for order, _, _ in rows]
    table = [(frequency, mass) for _, frequency, mass in rows]
    height = face.dims[1]

    def shape(index, points):
        order, axial = orders[index]
        return shell_lobe(int(order), bool(axial), height, points)

    return SurfaceAperture(nodes, weights, table, shape,
                           receiver=face.receiver)


def _wall(face, rows):
    radius, height = face.dims
    max_hz = max((frequency for _, frequency, _ in rows), default=1.0)
    nodes, weights = cylinder_surface(radius, height, max_hz)
    return _surface(face, rows, nodes, weights)


def _cap(face, rows):
    radius, height = face.dims
    max_hz = max((frequency for _, frequency, _ in rows), default=1.0)
    nodes, weights = spherical_cap_surface(radius, height, max_hz)
    orders = [order for order, _, _ in rows]
    table = [(frequency, mass) for _, frequency, mass in rows]

    def shape(index, points):
        order, axial = orders[index]
        return cap_lobe(int(order), bool(axial), radius, height, points)

    return SurfaceAperture(nodes, weights, table, shape,
                           receiver=face.receiver)


def _piston_pair_points(face):
    """End-face quadrature placed around the stated physical axis."""
    width, height, separation = face.dims
    count = 24
    x = (np.arange(count) + 0.5) / count * width - width / 2.0
    y = (np.arange(count) + 0.5) / count * height - height / 2.0
    xx, yy = np.meshgrid(x, y, indexing="ij")
    transverse = [value for value in range(3) if value != face.axis]
    halves = []
    for offset in (-separation / 2.0, separation / 2.0):
        plane = np.zeros((count, count, 3))
        plane[:, :, face.axis] = offset
        plane[:, :, transverse[0]] = xx
        plane[:, :, transverse[1]] = yy
        halves.append(plane.reshape(-1, 3))
    cell = width * height / (count * count)
    return np.vstack(halves), np.full(2 * count * count, cell)


def _piston_pair(face, rows):
    """Two parallel end faces of a stretch mode, both moving outward."""
    points, weights = _piston_pair_points(face)
    table = [(frequency, mass) for _, frequency, mass in rows]

    def shape(index, values):
        return np.ones(len(values))

    return SurfaceAperture(points, weights, table, shape,
                           receiver=face.receiver)


def _disk_pair(face, rows):
    """Two circular ends of a rod's stretch mode, both moving outward."""
    radius, separation = face.dims
    order = _quadrature_order(2.0 * radius, max(
        (frequency for _, frequency, _ in rows), default=1.0))
    nodes, weights = np.polynomial.legendre.leggauss(order)
    ratio = (nodes + 1.0) / 2.0
    radial = ratio * radius
    radial_weight = weights / 2.0 * radius
    count = max(16, 2 * order)
    angle = 2.0 * PI * (np.arange(count) + 0.5) / count
    angular = 2.0 * PI / count
    xx = np.outer(radial, np.cos(angle))
    yy = np.outer(radial, np.sin(angle))
    cell = np.outer(radial * radial_weight, np.full(count, angular))
    halves, cells = [], []
    for offset in (-separation / 2.0, separation / 2.0):
        halves.append(np.column_stack((
            xx.ravel(), yy.ravel(), np.full(xx.size, offset),
        )))
        cells.append(cell.ravel())
    table = [(frequency, mass) for _, frequency, mass in rows]

    def shape(index, values):
        return np.ones(len(values))

    return SurfaceAperture(np.vstack(halves), np.concatenate(cells), table,
                           shape, receiver=face.receiver)


def _torsion(face, rows):
    """A torsional warp: the bilinear normal velocity on one side face."""
    axis = face.axis
    first = (axis + 1) % 3
    second = (axis + 2) % 3
    dims = (face.dims[first], face.dims[second])

    def shape(points, m, n):
        return ((points[:, 0] / (dims[0] / 2.0))
                * (points[:, 1] / (dims[1] / 2.0)))

    return PlateAperture(dims, _plate_rows(rows), shape,
                         receiver=face.receiver)


def _block(face, rows):
    length = face.dims[0]

    def shape(points, order, _):
        return np.cos((order + 0.5) * math.pi * points[:, 0] / length)

    return PlateAperture(face.dims, _plate_rows(rows), shape,
                         sides=sides_for(face.back))


def _sphere(face, rows):
    radius = face.dims[0]
    max_hz = max((frequency for _, frequency, _ in rows), default=1.0)
    nodes, weights = sphere_surface(radius, max_hz)
    orders = [order[0] for order, _, _ in rows]
    table = [(frequency, mass) for _, frequency, mass in rows]

    def shape(index, points):
        x = np.clip(points[:, 2] / radius, -1.0, 1.0)
        return np.polynomial.legendre.legval(
            x, [0.0] * orders[index] + [1.0])

    return SurfaceAperture(nodes, weights, table, shape)


_BUILDERS = {
    "panel": _panel,
    "piston": _piston,
    "piston_pair": _piston_pair,
    "tilt": _tilt,
    "wall": _wall,
    "cap": _cap,
    "disk": _disk,
    "disk_piston": _disk_piston,
    "disk_pair": _disk_pair,
    "torsion": _torsion,
    "beam": _beam,
    "cosine_rod": _cosine_rod,
    "cosine_tread": _cosine_tread,
    "block": _block,
    "sphere": _sphere,
}


# The face kinds that can carry a second side: a thin sheet with a known
# thickness and something behind it, or one rigid face of a panel that has
# the same air on both sides. A closed surface, a pair of ends or a lumped
# port either already integrates its whole boundary or has no back.
_SIDED_KINDS = frozenset(
    {"panel", "block", "cosine_tread", "piston", "tilt"}
)
# The face kinds that state where they sit in the assembly or group frame.
_POSED_KINDS = frozenset({"panel", "piston", "tilt"})


def aperture(face, rows):
    """Build one face's aperture from its modal rows.

    Each row is ``(order, frequency_hz, modal_mass_kg)``: the face supplies
    the surface, the row supplies the mode index on it.
    """
    if face.back is not None and face.kind not in _SIDED_KINDS:
        raise ValueError(f"face kind {face.kind!r} has no second side")
    if face.posed and face.kind not in _POSED_KINDS:
        raise ValueError(f"face kind {face.kind!r} states no pose")
    return _BUILDERS[face.kind](face, tuple(rows))


def supports(kind: str) -> bool:
    """Whether this face kind has an aperture builder."""
    return kind in _BUILDERS
