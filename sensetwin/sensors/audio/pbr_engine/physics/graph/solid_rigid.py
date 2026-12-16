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

from ..faces import (
    ON_AXIS, Face, aperture as face_aperture, piston, piston_pair, tilt,
    torsion,
)
from .inertia import mass_inertia
from .model import ComponentModel, VectorPortMap
from .traction import (
    channel_frame,
    oriented_normal_column,
    rigid_traction_columns,
)
from .plate_rigid import _Coordinates, _band_hint

RIGID_LABELS = ("block_heave", "block_tilt_x", "block_tilt_y")
TILT_SHARE = 3.0
_MIN_ETA = 1.0e-5


def tilt_mass_kg(mass: float, dims, axis: int) -> float:
    """The rock's generalized mass about one horizontal centroid axis."""
    span = dims[axis]
    return mass * (1.0 + (dims[2] / span) ** 2) / TILT_SHARE


def twist_mass_kg(mass: float, dims) -> float:
    """The rigid yaw inertia about the block's local z centroid axis."""
    return mass * float(np.dot(dims[:2], dims[:2])) / 12.0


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


def _rigid_faces(dims, extra: bool = False) -> tuple[Face, ...]:
    """The surface each rigid coordinate moves: a piston and two tilts."""
    face = (dims[0], dims[1])
    faces = [piston(face), tilt(face, 0), tilt(face, 1)]
    if extra:
        faces.extend((
            piston_pair((dims[1], dims[2]), dims[0], axis=0),
            piston_pair((dims[0], dims[2]), dims[1], axis=1),
            torsion(dims, 2),
        ))
    return tuple(faces)


def _rigid_apertures(dims, mass: float, hint_hz: float, extra: bool = False):
    """One aperture per rigid coordinate, sampled on the bulk band."""
    masses = (mass, tilt_mass_kg(mass, dims, 0),
              tilt_mass_kg(mass, dims, 1))
    if extra:
        masses += (mass, mass, twist_mass_kg(mass, dims))
    return [
        face_aperture(face, [((), hint_hz, own_mass)])
        for face, own_mass in zip(_rigid_faces(dims, extra), masses)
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


def _vector_maps(spec, maps, base, dims, mass):
    """Six-DOF physical vector maps and their oriented scalar normals."""
    inertias = (tilt_mass_kg(mass, dims, 0), tilt_mass_kg(mass, dims, 1))
    twist = twist_mass_kg(mass, dims)
    out, normals = {}, {}
    for port in spec.ports:
        columns = np.zeros((next(iter(maps.values())).shape[0], 3))
        columns[:6] = rigid_traction_columns(
            port, dims, mass, inertias, twist)
        columns[6:, 0] = oriented_normal_column(
            port, base.port_maps[port.id][:, 0], include_bulk=not port.footing)
        out[port.id] = VectorPortMap(
            columns, channel_frame(port.normal, port.direction))
        normal = maps[port.id].copy()
        normal[:, 0] = columns[:, 0]
        normals[port.id] = normal
    return normals, out


def _rigid_labels(extra: int) -> tuple[str, ...]:
    return RIGID_LABELS + (("block_tx", "block_ty", "block_twist")
                           if extra else ())


def _rigid_inertia(dims, mass: float, extra: int) -> tuple:
    tilts = (mass_inertia(tilt_mass_kg(mass, dims, 0)),
             mass_inertia(tilt_mass_kg(mass, dims, 1)))
    if not extra:
        return (mass_inertia(mass),) + tilts
    twist = mass_inertia(twist_mass_kg(mass, dims))
    return ((mass_inertia(mass),) + tilts
            + (mass_inertia(mass), mass_inertia(mass), twist))


def _opt_in_maps(spec, maps, base, dims, mass, enabled: bool):
    if not enabled:
        return maps, {}
    return _vector_maps(spec, maps, base, dims, mass)


def with_rigid_body(base: ComponentModel, spec, dims, mass: float,
                    joint_eta: float, vector_traction: bool = False
                    ) -> ComponentModel:
    """Prepend normal rigidity and opted-in in-plane rigid coordinates."""
    from .plate_rigid import _Coordinates, _band_hint

    count = base.M.shape[0]
    extra = 3 if vector_traction else 0
    rigid_count = 3 + extra
    maps = {}
    for port in spec.ports:
        head = _port_map(port, base, dims, mass)
        zeros = np.zeros((extra, base.port_maps[port.id].shape[1]))
        maps[port.id] = np.vstack((head, zeros))
    stiffness = np.zeros((count + rigid_count, count + rigid_count))
    stiffness[3 + extra:, 3 + extra:] = base.K
    labels = _rigid_labels(extra)
    inertia = _rigid_inertia(dims, mass, extra)
    maps, vector_maps = _opt_in_maps(
        spec, maps, base, dims, mass, vector_traction)
    return ComponentModel(
        element_id=base.element_id,
        kind=base.kind,
        M=np.eye(count + rigid_count),
        K=stiffness,
        damping_eta=np.r_[np.full(rigid_count, max(joint_eta, _MIN_ETA)),
                          base.damping_eta],
        port_maps=maps,
        radiation_resistance=np.r_[
            np.zeros(rigid_count), base.radiation_resistance],
        labels=labels + base.labels,
        material=base.material,
        total_mass_kg=base.total_mass_kg,
        aperture=_Coordinates(
            _rigid_apertures(dims, mass, _band_hint(base), bool(extra)),
            base.aperture,
        ),
        faces=_rigid_faces(dims, bool(extra)) + tuple(base.faces),
        wavenumbers=(),
        modal_inertia=inertia + tuple(base.modal_inertia),
        vector_port_maps=vector_maps,
    )
