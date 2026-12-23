"""Physical plate bending at measured point positions."""

from itertools import takewhile

import numpy as np

from ..physics.graph.traction import oriented_normal_column
from ..physics.modal.free_disk import basis, pickup
from ..physics.modal.panel import cell_shape


def bending_basis(element, component):
    """Select the physical bending rows after six vector rigid modes."""
    if (element.planform, element.boundary) == ("circular", "free"):
        return basis(element, component.material.poisson)
    return _rectangular_basis(element, component)


def _rectangular_basis(element, component):
    if (element.kind, element.planform) != ("plate", "rectangular"):
        return None
    from ..physics.graph.element_free_panel import uses_free_field
    from ..physics.modal.free_panel import basis as free_panel

    if uses_free_field(element):
        dims = (*element.dims_m[:2], _thickness(element))
        return free_panel(component.material, dims,
                          component.total_mass_kg, element.ports)
    return _profile_orders(element, component)


def _thickness(element):
    return element.thickness_m or element.dims_m[2]


def _profile_orders(element, component):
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
    bending = slice(6, 6 + len(getattr(orders, "hz", orders)))
    mass = np.array([item.value for item in inertia[bending]])
    scale = oriented_normal_column(port, 1 / np.sqrt(mass))
    shape = _shape(element, orders, port.cell_m)
    anchor = np.asarray(port.position)

    reference = shape(anchor)

    def sample(offset):
        position = anchor + rotation.T @ offset
        delta = (shape(position) - reference) * scale
        return np.outer(delta @ rows[bending], axes[:, 0])

    return sample


def _shape(element, orders, cell):
    if hasattr(orders, "cell"):
        return lambda point: orders.cell(point, cell)
    if element.planform == "circular":
        return lambda point: pickup(orders, point, element.dims_m[0], cell)
    return lambda point: cell_shape(
        element.dims_m, element.boundary == "clamped", point, cell, orders)
