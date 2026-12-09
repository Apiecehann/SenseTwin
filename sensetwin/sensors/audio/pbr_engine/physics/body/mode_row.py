"""One compiled body mode and the radiating face it carries.

The row keeps the mode's excitation and damping data next to the physical
surface it radiates from, so the gain stage reads a face instead of a mode
label. A row without a face is a mode whose family has no physical surface
yet; the single-assumption migration cannot leave one in place.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ..faces import Face


class ModeRow(NamedTuple):
    """One mode: label, frequency, pickup, mass, loss and its radiating face."""

    label: str
    hz: float
    pickup: np.ndarray
    mass: float
    weight: float
    extra_eta: float
    area: float
    wavenumbers: tuple[float, float] | None
    face: Face | None
