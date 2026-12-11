"""Full-plate radiation of a plate's static boundary constraint modes."""
from __future__ import annotations

import numpy as np

from ..radiation import PlateAperture
from .assembly_radiation import _redirect
from .constraint_modes import constraint_value
from ..sided_kernel import sides_for


class BoundaryAperture:
    """The plate aperture with one full-field row per boundary coordinate."""

    def __init__(self, base, boundary):
        self.base = base
        self.boundary = boundary

    def gain_at(self, frequency_hz: float) -> np.ndarray:
        return np.r_[self.base.gain_at(frequency_hz),
                     self.boundary.gain_at(frequency_hz)]

    def gain_modal(self) -> np.ndarray:
        return np.r_[self.base.gain_modal(), self.boundary.gain_modal()]

    def with_receiver(self, receiver):
        """Redirect both full-field apertures without changing this one."""
        base = _redirect(self.base, receiver)
        boundary = _redirect(self.boundary, receiver)
        if base is None or boundary is None:
            return None
        return BoundaryAperture(base, boundary)

    def gain_track(self, frequencies, receivers, receiver_at, sample_rate):
        """Project both full fields at the tracked microphone positions."""
        from ..radiation_track import project_aperture_track

        return project_aperture_track(
            self, frequencies, receivers, receiver_at, sample_rate)


def boundary_aperture(base, dims, edges, correction, rows, masses, hint_hz,
                      receiver, back, position, normal, clamped):
    """Project each condensed boundary field over the plate's own surface."""
    table = [(index, 0, float(hint_hz), float(mass))
             for index, mass in enumerate(masses)]

    def shape(points, index, _):
        edge = edges[index]
        return constraint_value(edge, clamped, dims, points,
                                correction, rows, index)

    boundary = PlateAperture(
        dims, table, shape, receiver=receiver, sides=sides_for(back),
        position=position, normal=normal,
    )
    return BoundaryAperture(base, boundary)
