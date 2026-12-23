"""Reciprocal cylinder traction and closed-surface radiation."""

import numpy as np

from ...material.si.catalog import resolve_si_material
from ..disk_aperture import _grid
from ..radiation import SurfaceAperture, cylinder_surface
import sensetwin.sensors.audio.pbr_engine.physics.graph.element_numeric as en
from .frame3d_math import rigid_field
from .inertia import mass_inertia
from .model import ComponentModel, VectorPortMap
from .rod_ritz import adaptive, average, displacement, solve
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
    if element.max_modes is None:
        points = tuple(p.position for p in element.ports)
        waves, basis = adaptive(length, radius, mat.poisson,
                                points or ((0., radius, 0.),))
    else:
        waves, basis = solve(length, radius, mat.poisson, element.max_modes)
    return mat, mass, waves, basis


def _masses(length, radius, mass, count):
    params = [length, radius, mass, 0.]
    result = en.run(825, params, 3*(count+6), np.zeros(count))
    return result.reshape(3, -1)[2]


def _field(basis, points):
    rigid = rigid_field(points, basis[1][1]).transpose(0, 2, 1)
    return np.concatenate((rigid, displacement(basis, points)), axis=1)


def _port(port, basis, masses, distributed):
    frame = channel_frame(port.normal, port.direction)
    field = _field(basis, port.position)[0]
    if distributed:
        field[6:] = average(basis, port.position)
    return VectorPortMap(en.vector_map(frame, field, masses), frame)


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
    # Contract normal components in tiles so the full 3-D displacement
    # table need never coexist with the projected aperture.
    powers, scale, coeff = basis
    values = np.empty((len(masses), len(points)))
    for first in range(0, len(points), 1024):
        tile = slice(first, first + 1024)
        xyz, axis = points[tile], normals[tile]
        rigid = rigid_field(xyz, radius)
        values[:6, tile] = np.einsum("nci,nc->in", rigid, axis)
        terms = np.prod((xyz[:, None] / scale)**powers, axis=-1)
        modal = (terms @ coeff.reshape(len(powers), -1))
        field = modal.reshape(len(xyz), 3, -1)
        values[6:, tile] = np.einsum("nci,nc->in", field, axis)

    def shape(index, _):
        return values[index]

    return SurfaceAperture(points, weights, zip(frequencies, masses), shape)


def build_vector_rod(element, damping):
    validate_rod(element)
    mat, mass, waves, basis = _geometry(element)
    half, radius, _ = basis[1]
    params = [2*half, radius, mass, mat.wave_speed_m_s]
    result = en.run(825, params, 3*(len(waves)+6), waves)
    omega2, freq, masses = result.reshape(3, -1)
    maps = {p.id: _port(p, basis, masses, element.max_modes is None)
            for p in element.ports}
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
    def trace(point):
        if element.max_modes is None:
            return average(basis, point)
        return displacement(basis, point)[0]

    reference = trace(anchor)
    masses = np.full(len(rows)-6, mass)

    def sample(offset):
        point = en.local_point(anchor, rotation, offset)
        surface_normal(element.dims_m, point)
        change = trace(point) - reference
        return en.elastic(rows[6:], rotation, masses, change)

    return sample
