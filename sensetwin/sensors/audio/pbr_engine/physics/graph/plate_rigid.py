"""A plate's rigid-body coordinates: heave and a rock about each axis.

A rectangular plate whose edges are its own bending basis has nodal edges, so
a leg attachment near an edge carries almost no modal displacement and a leg
cannot load the top. These three coordinates complete the plate's Ritz basis
with the motions every point of the plate shares. A ``support`` junction at a
leg then couples the frame to the bending modes; without one the coordinates
keep zero stiffness and the assembler drops them as zero-frequency modes.

Each coordinate is peak-normalized like a bending mode, so its generalized
mass is the plate's own mass for the heave and a geometry-dependent share for
each tilt. Its
port map is the shape sampled at the port, and its face is the surface that
motion moves: a piston or a tilt, with a back when specified.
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


def _extended_map(port, base, dims, mass):
    head = _port_head(port, dims, mass)
    return np.vstack((head, base.port_maps[port.id]))


def _vector_maps(spec, base, dims, mass, masses):
    """Six-DOF physical vector maps and their oriented scalar normals."""
    tilt_mass, twist_mass = masses[1], masses[5]
    out, normals = {}, {}
    for port in spec.ports:
        columns = np.zeros((6 + len(base.M), 3))
        columns[:6] = rigid_traction_columns(
            port, dims, mass, (tilt_mass, tilt_mass), twist_mass)
        columns[6:, 0] = oriented_normal_column(
            port, base.port_maps[port.id][:, 0])
        out[port.id] = VectorPortMap(
            columns, channel_frame(port.normal, port.direction))
        normals[port.id] = columns[:, :1].copy()
    return normals, out


def _rigid_labels(extra: int) -> tuple[str, ...]:
    return RIGID_LABELS + (("plate_tx", "plate_ty", "plate_twist")
                           if extra else ())


def _rigid_masses(dims, mass, extra, circular):
    if circular:
        radius = dims[0] / 2
        # Cylinder diametral inertia divided by squared rim amplitude.
        tilt_mass = mass * (0.25 + (dims[2] / radius) ** 2 / 12)
        twist = mass * radius ** 2 / 2
    else:
        tilt_mass = mass / TILT_MASS_SHARE
        twist = mass * float(np.dot(dims[:2], dims[:2])) / 12.0
    return (mass, tilt_mass, tilt_mass, mass, mass, twist)[:3 + extra]


def _maps(spec, base, dims, mass, masses, extra):
    if extra:
        return _vector_maps(spec, base, dims, mass, masses)
    return {
        port.id: _extended_map(port, base, dims, mass)
        for port in spec.ports
    }, {}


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


def _faces(spec, dims, receiver, back, circular):
    if circular:
        return tuple(Face("rigid_disk", (dims[0] / 2,), receiver, axis=i)
                     for i in (2, 0, 1))
    return _rigid_faces(dims, receiver, back, spec.face_position,
                        spec.face_normal)


class _Coordinates:
    """Rigid motions followed by bending modes."""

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
    """Normal rigidity uses zero wavenumbers."""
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
    stiffness = np.zeros((count + rigid_count, count + rigid_count))
    stiffness[rigid_count:, rigid_count:] = base.K
    circular = spec.planform == "circular"
    masses = _rigid_masses(dims, mass, extra, circular)
    rigid_faces = _faces(spec, dims, receiver or ON_AXIS, back, circular)
    hint = _band_hint(base)
    rigid_apertures = [
        face_aperture(face, [((), hint, own_mass)])
        for face, own_mass in zip(rigid_faces, masses)
    ]
    labels = _rigid_labels(extra)
    # Traction uses angular yaw inertia, metadata uses rim travel in m.
    if circular:
        masses_si = masses[:-1] + (mass / 2,)
    else:
        masses_si = masses
    inertia = tuple(map(mass_inertia, masses_si))
    maps, vector_maps = _maps(spec, base, dims, mass, masses, extra)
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
