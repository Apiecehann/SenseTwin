"""The radiating-face vocabulary shared by both body compilers.

A face is the surface a mode radiates from: its kind, geometry, one-metre
receiver and the mode index on it. Both compilers build their aperture from
the same face, so a surface is described once and the legacy compiler cannot
drift from the graph.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .sided_kernel import BLOCKED, BackSide

ON_AXIS = (0.0, 0.0, 1.0)
# A bench is listened to off its normal: every symmetric lobe cancels on the
# axis, so an on-axis receiver would drop every even bench mode.
TABLE_RECEIVER = (0.30, 0.20, math.sqrt(0.87))
# A torsional warp is a quadrupole on the face: on the normal it cancels
# exactly, so its one receiver is diagonal in the face frame.
TORSION_RECEIVER = (0.5, 0.5, math.sqrt(0.5))


@dataclass(frozen=True)
class Face:
    """One radiating surface and the mode index it carries.

    ``position`` is the surface centre and ``normal`` its outward direction,
    both in the body's frame. A face that does not state them sits at the
    body origin facing +z, which is the only placement the single-face
    objects ever needed. An object with several faces states both, so the
    one-metre microphone sees each face's retarded phase from where it
    actually is instead of from a shared origin.
    """

    kind: str
    dims: tuple[float, ...]
    receiver: tuple[float, float, float] = ON_AXIS
    order: tuple[int, ...] = ()
    boundary: str = ""
    basis: str = ""
    axis: int = 0
    back: BackSide | None = None
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    normal: tuple[float, float, float] = ON_AXIS

    @property
    def surface(self) -> tuple:
        """The part of a face that several modes can share."""
        return (self.kind, self.dims, self.receiver, self.boundary,
                self.basis, self.axis, self.back, self.position, self.normal)

    @property
    def posed(self) -> bool:
        """Whether the face states a place of its own instead of the origin."""
        if self.kind == "piston_pair":
            # Its axis already places both end faces in local coordinates.
            return self.position != (0.0, 0.0, 0.0)
        return self.position != (0.0, 0.0, 0.0) or self.normal != ON_AXIS


def _order(order) -> tuple[int, ...]:
    """Normalize a scalar or a tuple mode index to a tuple."""
    if isinstance(order, (tuple, list)):
        return tuple(int(value) for value in order)
    return (int(order),)


def back_free(thickness_m):
    """A thin face whose second side radiates into open air."""
    return BackSide(float(thickness_m), "free")


def back_blocked(thickness_m, fraction=1.0):
    """A thin face whose second side rests on a rigid plane."""
    return BackSide(float(thickness_m), BLOCKED, float(fraction))


def panel(dims, order=(), boundary="supported", receiver=ON_AXIS, back=None,
          position=(0.0, 0.0, 0.0), normal=ON_AXIS):
    """A rectangular plate or tabletop mode."""
    return Face("panel", tuple(dims), receiver, _order(order), boundary,
                back=back, position=tuple(position), normal=tuple(normal))


def piston(dims, receiver=ON_AXIS, back=None):
    """A rigid rectangular face."""
    return Face("piston", tuple(dims), receiver, back=back)


def piston_pair(dims, separation, axis=2):
    """Two end faces of a stretch along one physical x/y/z axis."""
    if axis not in (0, 1, 2):
        raise ValueError("piston_pair axis must be local x, y or z")
    axis = int(axis)
    normal = tuple(float(index == axis) for index in range(3))
    return Face("piston_pair", (*tuple(dims), float(separation)),
                receiver=normal, axis=axis, normal=normal)


def tilt(dims, axis, receiver=ON_AXIS, back=None):
    """A rigid face rocking about one axis."""
    return Face("tilt", tuple(dims), receiver, axis=axis, back=back)


def wall(radius, height, order=()):
    """A cylinder wall's circumferential and axial family."""
    return Face("wall", (radius, height), (1.0, 0.0, 0.5 * height),
                _order(order))


def cap(radius, height, order=()):
    """A spherical cap, listened to off its axis."""
    mid = math.atan(height / radius)
    receiver = (math.sin(mid), 0.0, 0.5 * height - math.cos(mid))
    return Face("cap", (radius, height), receiver, _order(order))


def disk(radius, index=0, boundary="simply_supported"):
    """A circular plate's radial family."""
    return Face("disk", (radius,), ON_AXIS, (int(index),), boundary)


def disk_piston(radius):
    """A rigid circular face."""
    return Face("disk_piston", (radius,))


def disk_pair(radius, separation):
    """The two ends of a rod's stretch mode, both moving outward."""
    return Face("disk_pair", (float(radius), float(separation)))


def beam(dims, order=(), boundary="", basis="bending"):
    """A one-dimensional member's bending or axial mode."""
    return Face("beam", tuple(dims), ON_AXIS, _order(order), boundary, basis)


def cosine_rod(length, diameter, order=()):
    """A thin rod's free-free bending envelope."""
    return Face("cosine_rod", (length, diameter), ON_AXIS, _order(order))


def cosine_tread(length, width, order=(), back=None):
    """A thick plate's tread bending envelope."""
    return Face("cosine_tread", (length, width), ON_AXIS, _order(order),
                back=back)


def block(dims, basis="bend", order=(), back=None):
    """A block face: a bending cosine, an axial pair or a torsion warp."""
    return Face("block", tuple(dims), ON_AXIS, _order(order), basis=basis,
                back=back)


def torsion(dims, axis):
    """A block's torsional family; the warp is bilinear on a side face."""
    return Face("torsion", tuple(dims), TORSION_RECEIVER, (), basis="torsion",
                axis=int(axis))


def sphere(radius, order=()):
    """A solid sphere's spheroidal surface."""
    return Face("sphere", (radius,), ON_AXIS, _order(order))


# The builders live apart only to keep this vocabulary file small; the
# public import stays ``faces.aperture``.
from .apertures import aperture, supports  # noqa: E402
