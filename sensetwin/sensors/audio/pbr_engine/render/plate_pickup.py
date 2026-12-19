"""Physical rectangular plate bending at measured point positions."""

from itertools import takewhile

import numpy as np

from ..physics.graph.traction import oriented_normal_column
from ..physics.modal.shapes import plate_shape


def bending_basis(element, component):
    """Select the physical bending rows after six vector rigid modes."""
    if (element.kind, element.planform) != ("plate", "rectangular"):
        return None
    if not _physical(element.profile):
        return None
    # Appended boundary coordinates carry no mode order.
    orders = (face.order for face in component.faces[6:])
    return tuple(takewhile(bool, orders))


def _physical(profile):
    if profile is None:
        return True
    return profile.physical_ports and not profile.flat_pickup


def sampler(element, port, rows, metadata, axes, rotation):
    """Bind the opening pose and current assembly for one interval."""
    inertia, orders = metadata
    if not orders or port.kind != "point":
        return None
    bending = slice(6, 6 + len(orders))
    mass = np.array([item.value for item in inertia[bending]])
    scale = oriented_normal_column(port, 1 / np.sqrt(mass))
    modes = np.asarray(orders).T
    anchor = np.asarray(port.position)

    def shape(position):
        return plate_shape(element.dims_m, element.boundary == "clamped",
                           position[None, :], *modes)

    reference = shape(anchor)

    def sample(offset):
        position = anchor + rotation.T @ offset
        delta = (shape(position) - reference) * scale
        return np.outer(delta @ rows[bending], axes[:, 0])

    return sample
