"""Circular plate planform with supported or free-edge bending."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from ...core.constants import AIR_IMPEDANCE, C_AIR, PI
from ...material.si.catalog import resolve_si_material
from ..disk_aperture import free_disk, radial_disk
from ..faces import ON_AXIS, aperture as face_aperture
from ..faces import disk
from ..modal.free_disk import free_modes, pickup
from ..modal.plate import _plate_scale
from ..modal.shapes import DISK_ROOTS, disk_mean_square, disk_shape
from .circular_boundary import (
    boundary_ring,
    circular_aperture,
    circular_boundary,
    port_values,
)
from .inertia import mass_inertia
from .model import ComponentModel
from .parallel_damping import with_parallel_damping
from .spec import ElementSpec
from .validate_vector import validate_vector_traction

_AREA_MEANS = {
    "simply_supported": (0.5, -1.0 / 6.0),
    "clamped": (1.0 / 3.0, 0.0),
}
_MIN_ETA = 1.0e-5


def _modal_masses(mat, radius: float, thickness: float,
                  boundary: str, count: int) -> np.ndarray:
    total = mat.density_kg_m3*PI*radius*radius*thickness
    return np.asarray([
        total*disk_mean_square(boundary, index) for index in range(count)
    ])


def _point_map(port, radius: float, masses: np.ndarray, count: int,
               boundary: str):
    radial = math.hypot(port.position[0], port.position[1]) / radius
    column = [disk_shape(index, radial, boundary)
              for index in range(count)]
    return np.asarray(column, dtype=float)[:, None] / np.sqrt(masses)[:, None]


def _area_map(port, radius: float, masses: np.ndarray, count: int,
              boundary: str):
    column = [_AREA_MEANS[boundary][index] for index in range(count)]
    return np.asarray(column, dtype=float)[:, None] / np.sqrt(masses)[:, None]


def _ring_map(port, radius: float, masses: np.ndarray, count: int,
              boundary: str):
    radial = port.radius_m / radius
    column = [disk_shape(index, radial, boundary) for index in range(count)]
    values = np.repeat(
        np.asarray(column, dtype=float)[:, None], port.samples, axis=1)
    return values / np.sqrt(masses)[:, None]


_PORT_MAPS = {
    "point": _point_map,
    "area": _area_map,
    "ring": _ring_map,
}


def _port_map(port, radius: float, masses: np.ndarray, count: int,
              boundary: str):
    function = _PORT_MAPS.get(port.kind)
    if function is None:
        raise ValueError(
            f"circular plate port {port.id!r} does not support {port.kind!r}"
        )
    return function(port, radius, masses, count, boundary)


def _damping(mat, frequencies: np.ndarray) -> np.ndarray:
    eta = (mat.loss_factor_eta
           * (np.maximum(frequencies, 1.0) / 250.0) ** mat.eta_freq_exp)
    return np.maximum(eta, _MIN_ETA)


def _radiation(radius: float, frequencies: np.ndarray) -> np.ndarray:
    area = PI * radius * radius
    ka = 2.0 * PI * frequencies * radius / C_AIR
    sigma = ka * ka / (1.0 + ka * ka)
    return AIR_IMPEDANCE * area * sigma


def _with_rim(spec, mat, component, rows, named):
    """Append the named boundary ring's non-axisymmetric coordinates."""
    if boundary_ring(spec, named) is None:
        return component
    rim = circular_boundary(spec, mat)
    count = len(rim.orders)
    total = component.M.shape[0]
    scale = np.sqrt(rim.mass)
    frequencies = np.sqrt(rim.stiffness / rim.mass) / (2.0 * PI)
    maps = {
        port.id: np.vstack((
            component.port_maps[port.id],
            port_values(port, spec, mat, rim) / scale[:, None],
        ))
        for port in spec.ports
    }
    mass = np.eye(total + count)
    stiffness = np.zeros_like(mass)
    stiffness[:total, :total] = component.K
    stiffness[total:, total:] = np.diag(rim.stiffness / rim.mass)
    aperture = circular_aperture(
        spec.dims_m[0], spec.boundary, rows, rim,
        float(np.max(frequencies)), spec.face_receiver or ON_AXIS,
        mat.poisson,
    )
    return ComponentModel(
        element_id=component.element_id,
        kind=component.kind,
        M=mass,
        K=stiffness,
        damping_eta=np.r_[component.damping_eta, with_parallel_damping(
            spec, _damping(mat, frequencies), frequencies, rim.mass)],
        port_maps=maps,
        radiation_resistance=np.r_[component.radiation_resistance,
                                   np.zeros(count)],
        labels=component.labels + tuple(
            f"floor_rim_{order}" for order in rim.orders),
        material=component.material,
        total_mass_kg=component.total_mass_kg,
        aperture=aperture,
        faces=component.faces + (None,) * count,
        modal_inertia=component.modal_inertia + tuple(
            mass_inertia(value) for value in rim.mass
        ),
    )


def _radiators(spec, radius, count):
    faces = tuple(disk(radius, i, spec.boundary) for i in range(count))
    if spec.vector_traction:
        receiver = spec.face_receiver or ON_AXIS
        faces = tuple(replace(face, receiver=receiver) for face in faces)
    builder = radial_disk if spec.vector_traction else face_aperture
    return faces, builder


def _free_port(port, modes, radius, mass):
    if port.kind == "area":
        return np.zeros((len(modes), 1))
    values = pickup(modes, port.position, radius)
    return values[:, None] / math.sqrt(mass)


def _free_plate(spec):
    from .plate_rigid import with_rigid_body

    mat = resolve_si_material(spec.material)
    radius, _, thickness = spec.dims_m
    modes = free_modes(mat.poisson, spec.max_modes)
    count = len(modes)
    mass = mat.density_kg_m3 * PI * radius ** 2 * thickness
    masses = np.full(count, mass)
    factor = _plate_scale(mat, thickness) / radius ** 2
    omega = factor * np.array([mode.k ** 2 for mode in modes])
    frequencies = omega / (2 * PI)
    rows = [((), hz, mass) for hz in frequencies]
    receiver = spec.face_receiver or ON_AXIS
    component = ComponentModel(
        element_id=spec.id,
        kind="plate",
        M=np.eye(count),
        K=np.diag(omega ** 2),
        damping_eta=with_parallel_damping(
            spec, _damping(mat, frequencies), frequencies, masses),
        port_maps={p.id: _free_port(p, modes, radius, mass)
                   for p in spec.ports},
        radiation_resistance=_radiation(radius, frequencies),
        labels=tuple(f"free_disk_{i}" for i in range(count)),
        material=mat,
        total_mass_kg=mass,
        aperture=free_disk(radius, modes, rows, receiver),
        faces=(None,) * count,
        modal_inertia=(mass_inertia(mass),) * count,
    )
    dims = (2 * radius, 2 * radius, thickness)
    return with_rigid_body(spec, component, dims, mass, receiver, None,
                           vector_traction=True)


def build_circular_plate(spec: ElementSpec,
                         named: frozenset[str] = frozenset()
                         ) -> ComponentModel:
    """Compile the circular planform of a plate element."""
    validate_vector_traction(spec)
    if spec.boundary == "free":
        return _free_plate(spec)
    return _supported_plate(spec, named)


def _supported_plate(spec, named):
    roots = DISK_ROOTS.get(spec.boundary)
    if roots is None:
        raise ValueError(
            f"circular plate {spec.id!r} does not support "
            f"{spec.boundary!r}"
        )
    mat = resolve_si_material(spec.material)
    radius = spec.dims_m[0]
    thickness = spec.thickness_m or spec.dims_m[2]
    count = min(spec.max_modes, len(roots))
    scale = _plate_scale(mat, thickness)
    frequencies = np.asarray([
        root * scale / (2.0 * PI * radius * radius)
        for root in roots[:count]
    ])
    masses = _modal_masses(mat, radius, thickness, spec.boundary, count)
    port_maps = {
        port.id: _port_map(
            port, radius, masses, count, spec.boundary
        )
        for port in spec.ports
    }
    rows = [((index,), float(frequency), float(masses[index]))
            for index, frequency in enumerate(frequencies)]
    faces, builder = _radiators(spec, radius, count)
    component = ComponentModel(
        element_id=spec.id,
        kind="plate",
        M=np.eye(count),
        K=np.diag((2.0 * PI * frequencies) ** 2),
        damping_eta=with_parallel_damping(
            spec, _damping(mat, frequencies), frequencies, masses),
        port_maps=port_maps,
        radiation_resistance=_radiation(radius, frequencies),
        labels=tuple(
            f"floor_axisymmetric_{index + 1}" for index in range(count)
        ),
        material=mat,
        total_mass_kg=mat.density_kg_m3 * PI * radius * radius * thickness,
        aperture=builder(faces[0], rows),
        faces=faces,
        modal_inertia=tuple(mass_inertia(value) for value in masses),
    )
    if spec.vector_traction:
        from .plate_rigid import with_rigid_body

        dims = (2 * radius, 2 * radius, thickness)
        return with_rigid_body(
            spec, component, dims, component.total_mass_kg,
            spec.face_receiver, None, vector_traction=True)
    return _with_rim(spec, mat, component, rows, named)
