"""The radiating-face vocabulary shared by both body compilers.

A face is the surface a mode radiates from: its kind, geometry, one-metre
receiver, the mode index on it and the model class it belongs to. Both
compilers build their aperture here, so a surface is described once and the
legacy compiler cannot drift from the graph.
"""
from __future__ import annotations

import math
import zlib
from dataclasses import dataclass

import numpy as np

from .modal.shapes import beam_shape, cosine_shape, disk_shape, plate_shape
from .modal.shell import shell_lobe
from .radiation import (
    CircularPlateAperture,
    PlateAperture,
    SurfaceAperture,
    cylinder_surface,
    spherical_cap_surface,
)

ON_AXIS = (0.0, 0.0, 1.0)
# A bench is listened to off its normal: every symmetric lobe cancels on the
# axis, so an on-axis receiver would drop every even bench mode.
TABLE_RECEIVER = (0.30, 0.20, math.sqrt(0.87))
_TWO_PI = 2.0 * math.pi
_PHASE_BUCKETS = 10007


def diffuse_rotation(label: str, frequency_hz: float) -> complex:
    """A deterministic independent phase for a diffuse mode.

    A diffuse family claims no phase, so a render still needs one
    representative. Deriving it from the mode's identity instead of the render
    seed keeps a trace reproducible across runs.
    """
    key = f"{label}:{float(frequency_hz):.6f}".encode("utf-8")
    bucket = zlib.crc32(key) % _PHASE_BUCKETS
    angle = _TWO_PI * bucket / _PHASE_BUCKETS
    return complex(math.cos(angle), math.sin(angle))


@dataclass(frozen=True)
class Face:
    """One radiating surface and the mode index it carries.

    ``diffuse`` marks a mode whose family has no tracked shape. Its aperture
    may still be built for a phase reference, but its gain must keep the
    area-efficiency magnitude and must not claim the aperture's phase.
    """

    kind: str
    dims: tuple[float, ...]
    receiver: tuple[float, float, float] = ON_AXIS
    order: tuple[int, ...] = ()
    boundary: str = ""
    basis: str = ""
    axis: int = 0
    diffuse: bool = False

    @property
    def surface(self) -> tuple:
        """The part of a face that several modes can share."""
        return (self.kind, self.dims, self.receiver,
                self.boundary, self.basis, self.axis, self.diffuse)


def panel(dims, order=(), boundary="supported", receiver=ON_AXIS):
    """A rectangular plate or tabletop mode."""
    return Face("panel", tuple(dims), receiver, tuple(order), boundary)


def piston(dims, receiver=ON_AXIS):
    """A rigid rectangular face."""
    return Face("piston", tuple(dims), receiver)


def tilt(dims, axis, receiver=ON_AXIS):
    """A rigid face rocking about one axis."""
    return Face("tilt", tuple(dims), receiver, axis=axis)


def wall(radius, height, order=()):
    """A cylinder wall's circumferential and axial family."""
    return Face("wall", (radius, height), (1.0, 0.0, 0.5 * height),
                tuple(order))


def cap(radius, height, order=()):
    """A spherical cap, listened to off its axis."""
    mid = math.atan(height / radius)
    receiver = (math.sin(mid), 0.0, 0.5 * height - math.cos(mid))
    return Face("cap", (radius, height), receiver, tuple(order))


def disk(radius, boundary="simply_supported"):
    """A circular plate's radial family."""
    return Face("disk", (radius,), ON_AXIS, (), boundary)


def disk_piston(radius):
    """A rigid circular face."""
    return Face("disk_piston", (radius,))


def beam(dims, order=(), boundary="", basis="bending"):
    """A one-dimensional member's bending or axial mode."""
    return Face("beam", tuple(dims), ON_AXIS, (order,), boundary, basis)


def cosine_rod(length, diameter, order=()):
    """A thin rod's free-free bending envelope."""
    return Face("cosine_rod", (length, diameter), ON_AXIS, (order,))


def cosine_tread(length, width, order=()):
    """A thick plate's tread bending envelope."""
    return Face("cosine_tread", (length, width), ON_AXIS, (order,))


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
        receiver=face.receiver,
    )


def _piston(face, rows):
    return PlateAperture(
        face.dims, _plate_rows(rows),
        lambda points, m, n: np.ones(len(points)),
        receiver=face.receiver,
    )


def _tilt(face, rows):
    def shape(points, m, n):
        u = np.clip(0.5 + points[:, face.axis]
                    / face.dims[face.axis], 0.0, 1.0)
        return 2.0 * u - 1.0

    return PlateAperture(
        face.dims, _plate_rows(rows), shape,
        receiver=face.receiver,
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

    return PlateAperture(face.dims, _plate_rows(rows), shape)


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
    return _surface(face, rows, nodes, weights)


_BUILDERS = {
    "panel": _panel,
    "piston": _piston,
    "tilt": _tilt,
    "wall": _wall,
    "cap": _cap,
    "disk": _disk,
    "disk_piston": _disk_piston,
    "beam": _beam,
    "cosine_rod": _cosine_rod,
    "cosine_tread": _cosine_tread,
}


def aperture(face, rows):
    """Build one face's aperture from its modal rows.

    Each row is ``(order, frequency_hz, modal_mass_kg)``: the face supplies
    the surface, the row supplies the mode index on it.
    """
    return _BUILDERS[face.kind](face, tuple(rows))


def supports(kind: str) -> bool:
    """Whether this face kind has an aperture builder."""
    return kind in _BUILDERS
