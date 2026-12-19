"""Reciprocal cylinder traction and closed-surface radiation."""

import numpy as np

from ...material.si.catalog import resolve_si_material
from ..disk_aperture import _grid
from ..radiation import SurfaceAperture, cylinder_surface
from .inertia import mass_inertia
from .model import ComponentModel, VectorPortMap
from .rod_ritz import displacement, solve
from .spec import AssemblySpecError
from .traction import channel_frame
from .validate_rod import surface_normal, validate_rod


def _geometry(element):
    length, diameter, _ = element.dims_m
    radius = diameter / 2
    mat = resolve_si_material(element.material)
    if mat.poisson >= .5 or mat.category == "wood":
        raise AssemblySpecError("rod requires isotropic solid elasticity")
    mass = np.pi * radius**2 * length * mat.density_kg_m3
    waves, basis = solve(length, radius, mat.poisson, element.max_modes)
    return mat, mass, waves, basis


def _masses(length, radius, mass, count):
    tilt = .25 + (length / radius)**2 / 12
    return mass * np.r_[1., 1., 1., .5, tilt, tilt, np.ones(count)]


def _field(basis, points):
    radius = basis[1][1]
    xyz = np.atleast_2d(points)
    shifts = np.broadcast_to(np.eye(3), (len(xyz), 3, 3))
    turns = np.cross(shifts, xyz[:, None, :] / radius)
    return np.concatenate((shifts, turns, displacement(basis, xyz)), axis=1)


def _port(port, basis, masses):
    frame = channel_frame(port.normal, port.direction)
    field = _field(basis, port.position)[0]
    return VectorPortMap((field @ frame) / np.sqrt(masses[:, None]), frame)


def _surface(length, radius, highest):
    wall, area = cylinder_surface(radius, length, highest)
    wall = wall[:, [2, 0, 1]]
    wall[:, 0] -= length / 2
    normals = wall / radius
    normals[:, 0] = 0
    y, z, cell = _grid(radius, [((), highest, 1.)])
    right = np.column_stack((np.full(y.size, length / 2),
                             y.ravel(), z.ravel()))
    axial = np.broadcast_to([1., 0., 0.], right.shape)
    return (np.vstack((wall, right, -right)),
            np.vstack((normals, axial, -axial)),
            np.r_[area, cell.ravel(), cell.ravel()])


def _aperture(basis, frequencies, masses):
    half, radius, _ = basis[1]
    points, normals, weights = _surface(2 * half, radius, max(frequencies))
    values = np.einsum("nmc,nc->mn", _field(basis, points), normals)

    def shape(index, _):
        return values[index]

    return SurfaceAperture(points, weights, zip(frequencies, masses), shape)


def build_vector_rod(element, damping):
    validate_rod(element)
    mat, mass, waves, basis = _geometry(element)
    half, radius, _ = basis[1]
    omega2 = np.r_[np.zeros(6), waves * mat.wave_speed_m_s**2]
    freq = np.sqrt(omega2) / (2 * np.pi)
    masses = _masses(2 * half, radius, mass, len(waves))
    maps = {p.id: _port(p, basis, masses) for p in element.ports}
    rigid = ("rod_tx", "rod_ty", "rod_tz", "rod_rx", "rod_ry", "rod_rz")
    return ComponentModel(
        element_id=element.id,
        kind="rod",
        M=np.eye(len(freq)),
        K=np.diag(omega2),
        damping_eta=damping(mat, freq, element.boundary),
        port_maps={k: v.columns[:, :1] for k, v in maps.items()},
        vector_port_maps=maps,
        # Coherent radiation is computed from the live surface aperture.
        radiation_resistance=np.zeros_like(freq),
        labels=rigid + ("rod_elastic",) * len(waves),
        material=mat,
        total_mass_kg=mass,
        aperture=_aperture(basis, freq, masses),
        modal_inertia=tuple(map(mass_inertia, masses)),
    )


def rod_sampler(element, port, rows, rotation):
    """Add elastic motion only. The point wrench carries the rigid moment."""
    _, mass, _, basis = _geometry(element)
    anchor = np.asarray(port.position)
    reference = displacement(basis, anchor)[0]
    projection = rows[6:].T / np.sqrt(mass)

    def sample(offset):
        point = anchor + rotation.T @ offset
        surface_normal(element.dims_m, point)
        change = displacement(basis, point)[0] - reference
        return projection @ change @ rotation.T

    return sample
