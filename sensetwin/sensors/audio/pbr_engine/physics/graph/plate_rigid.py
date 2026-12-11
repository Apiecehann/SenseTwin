"""A plate's rigid-body coordinates: heave and a rock about each axis.

A rectangular plate whose edges are its own bending basis has nodal edges, so
a leg attachment near an edge carries almost no modal displacement and a leg
cannot load the top. These three coordinates complete the plate's Ritz basis
with the motions every point of the plate shares. A ``support`` junction at a
leg then couples the frame to the bending modes; without one the coordinates
keep zero stiffness and the assembler drops them as zero-frequency modes.

Each coordinate is peak-normalized like a bending mode, so its generalized
mass is the plate's own mass for the heave and a third of it for a tilt. Its
port map is the shape sampled at the port, and its face is the surface that
motion moves: a piston or a tilt, each with the plate's second side.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from ...core.constants import PI
from ..faces import ON_AXIS, Face, aperture as face_aperture, piston, tilt
from .assembly_radiation import _redirect
from .element_plate import _line_points, _ring_points
from .inertia import mass_inertia
from .model import ComponentModel
from .pose import face_group_normal, face_group_position

RIGID_LABELS = ("plate_heave", "plate_tilt_x", "plate_tilt_y")
TILT_MASS_SHARE = 3.0
_MIN_ETA = 1.0e-5


def _shape(dims):
    """The rigid displacement at a surface point, peak-normalized."""

    def shape(points, m, n):
        if (m, n) == (0, 0):
            return np.ones(len(points))
        if (m, n) == (1, 0):
            return 2.0 * points[:, 0] / dims[0]
        return 2.0 * points[:, 1] / dims[1]

    return shape


_GAUGE = {
    "point": lambda port: np.asarray([port.position], dtype=float),
    "ring": lambda port: _ring_points(port, port.samples),
    "line": _line_points,
}


def _gauge(port):
    """The surface points a port samples, or None for an area mean."""
    builder = _GAUGE.get(port.kind)
    return None if builder is None else builder(port)


def _port_head(port, dims, mass) -> np.ndarray:
    """The three rigid coordinates' normalized motion at one port."""
    if port.kind == "frame_line":
        from .plate_frame_line import frame_edge, rigid_trace

        return rigid_trace(frame_edge(port, dims), dims, mass)
    tilt_mass = math.sqrt(mass / TILT_MASS_SHARE)
    points = _gauge(port)
    if points is None:
        return np.asarray([[1.0 / math.sqrt(mass)], [0.0], [0.0]])
    return np.vstack((
        np.full(len(points), 1.0 / math.sqrt(mass)),
        2.0 * points[:, 0] / (dims[0] * tilt_mass),
        2.0 * points[:, 1] / (dims[1] * tilt_mass),
    ))


def _rigid_faces(dims, receiver, back, position,
                 normal) -> tuple[Face, Face, Face]:
    """The surface each rigid coordinate moves: a piston and two tilts."""
    faces = (
        piston(dims, receiver=receiver, back=back),
        tilt(dims, 0, receiver=receiver, back=back),
        tilt(dims, 1, receiver=receiver, back=back),
    )
    return tuple(replace(face, position=position, normal=normal)
                 for face in faces)


def _rigid_apertures(dims, receiver, back, mass, hint_hz, position, normal):
    """One aperture per rigid coordinate, sampled on the plate's band."""
    masses = (mass, mass / TILT_MASS_SHARE, mass / TILT_MASS_SHARE)
    faces = _rigid_faces(dims, receiver, back, position, normal)
    return [
        face_aperture(face, [((), hint_hz, own_mass)])
        for face, own_mass in zip(faces, masses)
    ]


class _Coordinates:
    """One plate's coordinates: three rigid motions, then its bending modes."""

    def __init__(self, rigid, modal):
        self.rigid = tuple(rigid)
        self.modal = modal

    def gain_at(self, frequency_hz):
        parts = [each.gain_at(frequency_hz) for each in self.rigid]
        parts.append(self.modal.gain_at(frequency_hz))
        return np.concatenate(parts)

    def gain_modal(self):
        parts = [each.gain_modal() for each in self.rigid]
        parts.append(self.modal.gain_modal())
        return np.concatenate(parts)

    def with_receiver(self, receiver):
        """Redirect every coordinate's aperture without changing this one."""
        rigid = [_redirect(each, receiver) for each in self.rigid]
        modal = _redirect(self.modal, receiver)
        if modal is None or any(each is None for each in rigid):
            return None
        return _Coordinates(rigid, modal)


def _band_hint(component: ComponentModel) -> float:
    """A frequency the rigid faces' quadrature can be sampled on."""
    values = np.maximum(np.diag(component.K), 0.0)
    highest = float(np.max(np.sqrt(values))) / (2.0 * PI)
    return max(highest, 1.0)


def _rigid_wavenumbers(base: ComponentModel):
    """The bending wavenumbers behind three rigid coordinates, or none."""
    if not base.wavenumbers:
        return ()
    return ((0.0, 0.0),) * 3 + tuple(base.wavenumbers)


def with_rigid_body(spec, base: ComponentModel, dims, mass: float,
                    receiver, back) -> ComponentModel:
    """Prepend a plate's three rigid-body coordinates to its component."""
    count = base.M.shape[0]
    maps = {
        port.id: np.vstack((_port_head(port, dims, mass),
                            base.port_maps[port.id]))
        for port in spec.ports
    }
    stiffness = np.zeros((count + 3, count + 3))
    stiffness[3:, 3:] = base.K
    position = face_group_position(spec)
    normal = face_group_normal(spec)
    return ComponentModel(
        element_id=base.element_id,
        kind=base.kind,
        M=np.eye(count + 3),
        K=stiffness,
        damping_eta=np.r_[np.full(3, _MIN_ETA), base.damping_eta],
        port_maps=maps,
        radiation_resistance=np.r_[np.zeros(3), base.radiation_resistance],
        labels=RIGID_LABELS + base.labels,
        material=base.material,
        total_mass_kg=base.total_mass_kg,
        aperture=_Coordinates(
            _rigid_apertures(dims, receiver or ON_AXIS, back, mass,
                             _band_hint(base), position, normal),
            base.aperture,
        ),
        faces=_rigid_faces(dims, receiver or ON_AXIS, back,
                           position, normal) + base.faces,
        wavenumbers=_rigid_wavenumbers(base),
        modal_inertia=(
            mass_inertia(mass),
            mass_inertia(mass / TILT_MASS_SHARE),
            mass_inertia(mass / TILT_MASS_SHARE),
        ) + (base.modal_inertia or (
            mass_inertia(1.0),
        ) * count),
    )
