"""A solid's rigid-body coordinates: heave and a rock about each axis.

A block standing on its footprint can heave and rock as a whole; those are
not bulk modes of the stock. The coordinates are peak-normalized like the
block's own modes: the heave carries the whole mass, and a rock about a
horizontal axis carries the mass the block's thickness adds to the rotary
inertia. A support junction at a foot then couples the rock to the ground;
without one the coordinates keep zero stiffness and the assembler drops
them, so a free block keeps its bulk modes only.
"""
from __future__ import annotations

import math

import numpy as np

from ..faces import ON_AXIS, Face, aperture as face_aperture, piston, tilt
from .inertia import mass_inertia
from .model import ComponentModel
from .plate_rigid import _Coordinates, _band_hint

RIGID_LABELS = ("block_heave", "block_tilt_x", "block_tilt_y")
TILT_SHARE = 3.0
_MIN_ETA = 1.0e-5


def tilt_mass_kg(mass: float, dims, axis: int) -> float:
    """The rock's generalized mass about one horizontal centroid axis."""
    span = dims[axis]
    return mass * (1.0 + (dims[2] / span) ** 2) / TILT_SHARE


def _port_head(port, dims, mass: float) -> np.ndarray:
    """The three rigid coordinates' normalized motion at one port."""
    tilt_x = math.sqrt(tilt_mass_kg(mass, dims, 0))
    tilt_y = math.sqrt(tilt_mass_kg(mass, dims, 1))
    x, y, _ = port.position
    return np.asarray([
        [1.0 / math.sqrt(mass)],
        [2.0 * x / (dims[0] * tilt_x)],
        [2.0 * y / (dims[1] * tilt_y)],
    ])


def _rigid_faces(dims) -> tuple[Face, Face, Face]:
    """The surface each rigid coordinate moves: a piston and two tilts."""
    face = (dims[0], dims[1])
    return (piston(face), tilt(face, 0), tilt(face, 1))


def _rigid_apertures(dims, mass: float, hint_hz: float):
    """One aperture per rigid coordinate, sampled on the bulk band."""
    masses = (mass, tilt_mass_kg(mass, dims, 0),
              tilt_mass_kg(mass, dims, 1))
    return [
        face_aperture(face, [((), hint_hz, own_mass)])
        for face, own_mass in zip(_rigid_faces(dims), masses)
    ]


def _port_map(port, base: ComponentModel, dims, mass: float):
    """One port's row: the rigid head, plus its bulk motion when it is struck.

    A footing port is support-only: the family's support rows are a lumped
    rigid foundation, so it carries the three rigid coordinates and not the
    bulk motion the struck face points see.
    """
    head = _port_head(port, dims, mass)
    bulk = base.port_maps[port.id]
    return np.vstack((head, np.zeros_like(bulk) if port.footing else bulk))


def with_rigid_body(base: ComponentModel, spec, dims, mass: float,
                    joint_eta: float) -> ComponentModel:
    """Prepend a solid's three rigid-body coordinates to its component."""
    count = base.M.shape[0]
    maps = {
        port.id: _port_map(port, base, dims, mass)
        for port in spec.ports
    }
    stiffness = np.zeros((count + 3, count + 3))
    stiffness[3:, 3:] = base.K
    return ComponentModel(
        element_id=base.element_id,
        kind=base.kind,
        M=np.eye(count + 3),
        K=stiffness,
        damping_eta=np.r_[np.full(3, max(joint_eta, _MIN_ETA)),
                          base.damping_eta],
        port_maps=maps,
        radiation_resistance=np.r_[np.zeros(3), base.radiation_resistance],
        labels=RIGID_LABELS + base.labels,
        material=base.material,
        total_mass_kg=base.total_mass_kg,
        aperture=_Coordinates(
            _rigid_apertures(dims, mass, _band_hint(base)),
            base.aperture,
        ),
        faces=_rigid_faces(dims) + tuple(base.faces),
        wavenumbers=(),
        modal_inertia=(
            mass_inertia(mass),
            mass_inertia(tilt_mass_kg(mass, dims, 0)),
            mass_inertia(tilt_mass_kg(mass, dims, 1)),
        ) + tuple(base.modal_inertia),
    )
