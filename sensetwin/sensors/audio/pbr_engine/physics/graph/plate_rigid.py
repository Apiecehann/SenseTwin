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
from .model import ComponentModel, VectorPortMap
from .traction import (
    channel_frame,
    oriented_normal_column,
    rigid_traction_columns,
)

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


class _SilentAperture:
    """An in-plane rigid coordinate has no normal-surface radiation."""

    def gain_at(self, frequency_hz):
        return np.zeros(1, dtype=complex)

    def gain_modal(self):
        return np.zeros(1, dtype=complex)

    def with_receiver(self, receiver):
        return self


def _extended_map(port, base, dims, mass, extra):
    head = _port_head(port, dims, mass)
    return np.vstack((head, np.zeros((extra, head.shape[1])),
                      base.port_maps[port.id]))


def _vector_maps(spec, maps, base, dims, mass):
    """Six-DOF physical vector maps and their oriented scalar normals."""
    tilt_mass = mass / TILT_MASS_SHARE
    twist_mass = mass * float(np.dot(dims[:2], dims[:2])) / 12.0
    out, normals = {}, {}
    for port in spec.ports:
        columns = np.zeros((next(iter(maps.values())).shape[0], 3))
        columns[:6] = rigid_traction_columns(
            port, dims, mass, (tilt_mass, tilt_mass), twist_mass)
        columns[6:, 0] = oriented_normal_column(
            port, base.port_maps[port.id][:, 0])
        out[port.id] = VectorPortMap(
            columns, channel_frame(port.normal, port.direction))
        normal = maps[port.id].copy()
        normal[:, 0] = columns[:, 0]
        normals[port.id] = normal
    return normals, out


def _rigid_labels(extra: int) -> tuple[str, ...]:
    return RIGID_LABELS + (("plate_tx", "plate_ty", "plate_twist")
                           if extra else ())


def _rigid_inertia(dims, mass: float, extra: int) -> tuple:
    tilts = (mass_inertia(mass / TILT_MASS_SHARE),) * 2
    twist = mass * float(np.dot(dims[:2], dims[:2])) / 12.0
    return ((mass_inertia(mass),) + tilts
            + (mass_inertia(mass), mass_inertia(mass), mass_inertia(twist))
            if extra else (mass_inertia(mass),) + tilts)


def _opt_in_maps(spec, maps, base, dims, mass, enabled: bool):
    if not enabled:
        return maps, {}
    return _vector_maps(spec, maps, base, dims, mass)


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


def _rigid_wavenumbers(base: ComponentModel, extra: int):
    """Bending wavenumbers for normal rigidity and none for in-plane motion."""
    if not base.wavenumbers:
        return ()
    return ((0.0, 0.0),) * 3 + (None,) * extra + tuple(base.wavenumbers)


def with_rigid_body(spec, base: ComponentModel, dims, mass: float,
                    receiver, back, vector_traction: bool = False
                    ) -> ComponentModel:
    """Prepend normal rigidity and opted-in in-plane rigid coordinates."""
    count = base.M.shape[0]
    extra = 3 if vector_traction else 0
    rigid_count = 3 + extra
    maps = {
        port.id: _extended_map(port, base, dims, mass, extra)
        for port in spec.ports
    }
    stiffness = np.zeros((count + rigid_count, count + rigid_count))
    stiffness[3 + extra:, 3 + extra:] = base.K
    position = spec.face_position
    normal = spec.face_normal
    rigid_faces = _rigid_faces(
        dims, receiver or ON_AXIS, back, position, normal)
    rigid_apertures = _rigid_apertures(
        dims, receiver or ON_AXIS, back, mass, _band_hint(base),
        position, normal)
    labels = _rigid_labels(extra)
    inertia = _rigid_inertia(dims, mass, extra)
    maps, vector_maps = _opt_in_maps(
        spec, maps, base, dims, mass, vector_traction)
    return ComponentModel(
        element_id=base.element_id,
        kind=base.kind,
        M=np.eye(count + rigid_count),
        K=stiffness,
        damping_eta=np.r_[np.full(rigid_count, _MIN_ETA), base.damping_eta],
        port_maps=maps,
        radiation_resistance=np.r_[
            np.zeros(rigid_count), base.radiation_resistance],
        labels=labels + base.labels,
        material=base.material,
        total_mass_kg=base.total_mass_kg,
        aperture=_Coordinates(
            rigid_apertures + [_SilentAperture()] * extra, base.aperture),
        faces=rigid_faces + (None,) * extra + base.faces,
        wavenumbers=_rigid_wavenumbers(base, extra),
        modal_inertia=inertia + (base.modal_inertia or (
            mass_inertia(1.0),
        ) * count),
        vector_port_maps=vector_maps,
    )
