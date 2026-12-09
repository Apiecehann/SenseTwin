"""The second side of a thin face and the environment it radiates into.

A thin surface has two sides. The front faces the receiver; the back is the
same surface displaced along the normal by the body's thickness. What stands
behind that back side decides how much of the second side radiates:

``free``
    Open air. The back side carries the opposite normal, so a compact mode
    cancels to a dipole whose strength grows with the thickness.
``blocked``
    A rigid plane in contact. The image doubles the front pressure and the
    back side is not integrated; a fraction between zero and one blends the
    two limits for a partly supported face.
``cavity``
    Enclosed air that the assembly already models as a compliance. Neither
    side radiates here.

The side weights are relative: the aperture keeps applying the one
free-field constant, so a face without a back keeps its exact arithmetic.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

FREE = "free"
BLOCKED = "blocked"
CAVITY = "cavity"
ENVIRONMENTS = frozenset({FREE, BLOCKED, CAVITY})

_ONE_SIDE = ((0.0, 1.0),)
# A product rule in (cos theta, phi). Four Gauss nodes integrate a zonal
# pattern up to cos^7 exactly, which covers the dipole's cos^2 and a plate's
# low modes; eight azimuthal samples resolve the four-lobe patterns a
# rectangular face produces. A face whose far field is a narrow beam is a
# first-order estimate at this resolution, not an exact solid angle integral.
_GAUSS, _GAUSS_WEIGHT = np.polynomial.legendre.leggauss(4)
_PHI_SAMPLES = 8


def _directions(positive_only: bool, scale: float):
    """Equal-solid-angle directions and their share of the mean."""
    out = []
    for cos_t, weight in zip(_GAUSS, _GAUSS_WEIGHT):
        if positive_only and cos_t <= 0.0:
            continue
        sin_t = math.sqrt(max(0.0, 1.0 - cos_t * cos_t))
        share = scale * float(weight) / 2.0 / _PHI_SAMPLES
        for index in range(_PHI_SAMPLES):
            angle = 2.0 * math.pi * (index + 0.5) / _PHI_SAMPLES
            out.append(((sin_t * math.cos(angle),
                         sin_t * math.sin(angle), float(cos_t)), share))
    return out


# Full sphere and half-space. A weight is one sample's share of the
# solid-angle mean; the half-space weights carry the missing half as a factor
# two, which is what turns the image into the doubled front pressure.
_FULL = _directions(False, 1.0)
_UPPER = _directions(True, 1.0)
FULL_DIRECTIONS = tuple(direction for direction, _ in _FULL)
FULL_WEIGHTS = tuple(weight for _, weight in _FULL)
UPPER_DIRECTIONS = tuple(direction for direction, _ in _UPPER)
UPPER_WEIGHTS = tuple(weight for _, weight in _UPPER)

_POWER = {
    FREE: (FULL_DIRECTIONS, FULL_WEIGHTS),
    BLOCKED: (UPPER_DIRECTIONS, UPPER_WEIGHTS),
    # A cavity back leaves one outer side and no direction set, which is the
    # one-sided value the face had before it named an environment.
    CAVITY: None,
}


@dataclass(frozen=True)
class BackSide:
    """The second side of a thin face: its thickness and what is behind it."""

    thickness_m: float
    environment: str = FREE
    blocked: float = 1.0

    def __post_init__(self):
        if (self.environment not in ENVIRONMENTS
                or not math.isfinite(self.thickness_m)
                or self.thickness_m < 0.0
                or not 0.0 <= self.blocked <= 1.0):
            raise ValueError(
                f"invalid back side {self.environment!r} "
                f"t={self.thickness_m!r} blocked={self.blocked!r}")


def _blocked_fraction(back: BackSide) -> float:
    """How much of the back side a rigid plane blocks; a free back is zero."""
    return back.blocked if back.environment == BLOCKED else 0.0


def sides_for(back: BackSide | None) -> tuple[tuple[float, float], ...]:
    """Side planes as ``(z_m, relative weight)`` along the face normal."""
    if back is None or back.environment == CAVITY:
        # No back side: the face radiates through its outer side only.
        return _ONE_SIDE
    fraction = _blocked_fraction(back)
    front = 1.0 + fraction
    rear = 1.0 - fraction
    return ((0.0, front), (-float(back.thickness_m), -rear))


def power_spec(back: BackSide | None):
    """Directions and weights whose weighted sum is the radiated power."""
    return None if back is None else _POWER[back.environment]

