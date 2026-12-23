"""Contract large modal maps before applying the propagation kernel."""

import numpy as np

from .numeric_radiation import project
from .element_wall import WallAperture
from .drive_calibration import GroupedAperture
from ..radiation_warp import flush_nodes
from .assembly_radiation import _track


def project_large(projector, aperture, block, frequencies, receiver):
    if len(block) <= 16:
        return None
    return projector(aperture, block, frequencies, receiver)


def receiving(aperture, block, frequencies, receiver):
    if isinstance(aperture, WallAperture):
        from ..modal.wall_projection import direct
        return direct(aperture, block, frequencies, receiver)
    result = _track(aperture, frequencies, receiver[None, :], block.T)
    if result is None:
        return None
    flush_nodes()
    ones = np.ones((1, len(frequencies)))
    return project(ones, frequencies, result[:, :, None], phase=True)[0][:, 0]


def directional(aperture, block, frequencies, receivers):
    if isinstance(aperture, GroupedAperture):
        return None
    if isinstance(aperture, WallAperture):
        from ..modal.wall_projection import far
        return far(aperture, block, frequencies, receivers)
    return _directional_track(aperture, block, frequencies, receivers)


def _directional_track(aperture, block, frequencies, receivers):
    result = _track(aperture, frequencies, receivers, block.T)
    if result is None:
        return None
    return result[:, :, None]
