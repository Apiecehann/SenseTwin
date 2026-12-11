"""Coherent Rayleigh radiation from the twelve surfaces of a 3D frame."""
from __future__ import annotations

import numpy as np

from ...core.constants import AUDIO_BAND_HZ
from ..radiation import SurfaceAperture, _quadrature_order
from .frame3d_geometry import beams, corners
from .frame3d_math import hermite, rigid_field


_FACE_SIDES = ((1, -1), (1, 1), (2, -1), (2, 1))


def _face_grid(beam, start, axial, axial_weight, nodes, gauss,
               width, height, axis, side):
    span = (width, height)[axis - 1]
    cross = nodes * span / 2
    cross_weight = gauss * span / 2
    ss, cc = np.meshgrid(axial, cross, indexing="ij")
    yy = np.where(axis == 1, side * width / 2, cc)
    zz = np.where(axis == 1, cc, side * height / 2)
    world = (start + ss[..., None] * beam[2] * beam[3]
             + yy[..., None] * beam[4] + zz[..., None] * beam[5])
    normal = side * (beam[4], beam[5])[axis - 1]
    count = world.shape[0] * world.shape[1]
    return (world.reshape(-1, 3),
            np.outer(axial_weight, cross_weight).ravel(),
            np.column_stack((ss.ravel(), yy.ravel(), zz.ravel())),
            np.tile(normal, (count, 1)))


def _beam_surface(owner, beam, spec, nodes, gauss):
    order = _quadrature_order(beam[2], AUDIO_BAND_HZ)
    axial, axial_weight = np.polynomial.legendre.leggauss(order)
    axial = (axial + 1) / 2
    axial_weight = axial_weight * beam[2] / 2
    start = np.asarray(corners(spec.dims_m)[beam[0]])
    faces = [_face_grid(beam, start, axial, axial_weight, nodes, gauss,
                        *spec.section_dims_m, axis, side)
             for axis, side in _FACE_SIDES]
    return (np.vstack([face[0] for face in faces]),
            np.concatenate([face[1] for face in faces]),
            np.full(sum(len(face[0]) for face in faces), owner),
            np.vstack([face[2] for face in faces]),
            np.vstack([face[3] for face in faces]))


def _surface_grid(spec):
    nodes, gauss = np.polynomial.legendre.leggauss(4)
    surfaces = [_beam_surface(owner, beam, spec, nodes, gauss)
                for owner, beam in enumerate(beams(spec.dims_m))]
    return tuple(np.concatenate([surface[index] for surface in surfaces])
                 for index in range(5))


def _local_displacement(beam, coordinate, values, scale):
    s, y, z = values.T
    h00, h10, h01, h11 = hermite(s)
    axial = np.zeros((12, len(s)))
    vertical = np.zeros_like(axial)
    transverse = np.zeros_like(axial)
    twist = np.zeros_like(axial)
    axial[0], axial[6] = 1 - s, s
    vertical[1], vertical[5] = h00, h10 * beam[2] / scale
    vertical[7], vertical[11] = h01, h11 * beam[2] / scale
    transverse[2], transverse[4] = h00, -h10 * beam[2] / scale
    transverse[8], transverse[10] = h01, -h11 * beam[2] / scale
    twist[3], twist[9] = (1 - s) / scale, s / scale
    return np.column_stack((axial[coordinate], vertical[coordinate]
                            + twist[coordinate] * z,
                            transverse[coordinate] - twist[coordinate] * y))


class FrameAperture:
    """Physical frame field projected to one metre, then mass-normalized."""

    def __init__(self, spec, size, inverse, rigid=False):
        self.inverse = inverse
        self.rigid = rigid
        self.scale = max(spec.dims_m)
        self.members = beams(spec.dims_m)
        self.corner_points = np.asarray(corners(spec.dims_m))
        points, weights, owners, coordinates, normals = _surface_grid(spec)
        self._shape_rows = np.asarray([
            self._shape(index, owners, coordinates, normals, points)
            for index in range(size)
        ])
        self._shape_rows.setflags(write=False)
        self.surface = SurfaceAperture(
            points, weights, [(AUDIO_BAND_HZ, 1.0)] * size,
            lambda index, _: self._shape_rows[index],
            receiver=(0.0, 0.0, 1.0),
        )

    def _shape(self, index, owners, coordinates, normals, points=None):
        if self.rigid:
            if points is None:
                points = self.surface.points
            fields = rigid_field(points, self.scale)
            return np.einsum("na,na->n", fields[:, :, index], normals)
        return self._elastic_shape(index, owners, coordinates, normals)

    def _elastic_shape(self, index, owners, coordinates, normals):
        result = np.zeros(len(owners))
        for owner, beam in enumerate(self.members):
            selected = owners == owner
            if not np.any(selected):
                continue
            result[selected] = self._member_shape(
                index, beam, coordinates[selected], normals[selected])
        return result

    def _member_shape(self, index, beam, coordinates, normals):
        dofs = np.r_[np.arange(beam[0] * 6, beam[0] * 6 + 6),
                     np.arange(beam[1] * 6, beam[1] * 6 + 6)]
        if index not in dofs:
            return np.zeros(len(coordinates))
        local_index = int(np.flatnonzero(dofs == index)[0])
        displacement = _local_displacement(
            beam, local_index, coordinates, self.scale)
        rotation = np.column_stack((beam[3], beam[4], beam[5]))
        world = displacement @ rotation.T
        return np.einsum("na,na->n", world, normals)

    def gain_at(self, frequency_hz):
        return self.inverse @ self.surface.gain_at(frequency_hz)

    def gain_modal(self):
        return self.inverse @ self.surface.gain_modal()

    def with_receiver(self, receiver):
        """Redirect the rail surface without changing this aperture."""
        from copy import copy
        from .assembly_radiation import _redirect

        surface = _redirect(self.surface, receiver)
        if surface is None:
            return None
        out = copy(self)
        out.surface = surface
        return out

    def gain_track(self, frequencies, receivers, receiver_at, sample_rate):
        """Project rail coordinates directly at each tracked microphone."""
        from ..radiation_track import project_aperture_track

        return project_aperture_track(
            self, frequencies, receivers, receiver_at, sample_rate)
