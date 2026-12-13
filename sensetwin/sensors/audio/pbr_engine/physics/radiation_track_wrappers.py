"""Composed-aperture dispatch for sample-tracked radiation projection."""
from __future__ import annotations


def _wrapper(aperture, frequencies, receivers, receiver_at, sample_rate,
             track_geometry=None):
    from . import radiation_track as track
    from .aperture_pose import PosedAperture
    from .graph.boundary_aperture import BoundaryAperture
    from .graph.drive_calibration import GroupedAperture
    from .graph.frame3d_aperture import FrameAperture
    from .graph.plate_rigid import _Coordinates, _SilentAperture

    cases = (
        (_SilentAperture, track._silent),
        (PosedAperture, track._posed),
        (BoundaryAperture, track._boundary),
        (_Coordinates, track._coordinates),
        (GroupedAperture, track._grouped),
        (FrameAperture, track._frame),
    )
    for kind, project in cases:
        if isinstance(aperture, kind):
            return project(aperture, frequencies, receivers, receiver_at,
                           sample_rate, track_geometry)
    return None
