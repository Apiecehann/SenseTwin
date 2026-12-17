"""Aperture eligibility checks for packed listener gain preparation."""
from __future__ import annotations


def has_frame_aperture(aperture) -> bool:
    """Reject frame apertures that have no packed leaf-surface equivalent."""
    from ..physics.graph.frame3d_aperture import FrameAperture

    if isinstance(aperture, FrameAperture):
        return True
    return any(child is not None and has_frame_aperture(child)
               for child in aperture_children(aperture))


def aperture_children(aperture):
    """Return composed aperture children in their declared traversal order."""
    children = []
    for name in ("base", "boundary", "surface", "rigid", "modal"):
        value = getattr(aperture, name, None)
        children.extend(value if isinstance(value, (tuple, list)) else (value,))
    groups = getattr(aperture, "groups", ())
    children.extend(child for _indices, child in groups)
    return children
