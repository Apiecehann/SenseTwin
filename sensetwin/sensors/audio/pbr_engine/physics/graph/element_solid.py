"""Solid element: rectangular block or sphere bulk modes."""
from __future__ import annotations

import math

import numpy as np

from ...core.constants import AIR_IMPEDANCE, C_AIR, PI
from ...material.si.catalog import resolve_si_material
from ..faces import Face, aperture as face_aperture
from ..faces import block, disk_piston, piston, piston_pair, sphere, torsion
from ..modal.block_axes import block_axes
from ..modal.plate import _block_mode_specs
from .drive_calibration import (
    aperture_rows,
    grouped_aperture,
    mode_weights,
    point_coupling,
    point_maps,
)
from .inertia import mass_inertia
from .model import ComponentModel
from .spec import ElementSpec

_MIN_ETA = 1.0e-5
_SPHERE_ORDERS = np.arange(2, 6)


def _block_special_face(label: str, spec, dims, axes):
    """A torsion or bending face, or None for the remaining block family."""
    if label == "torsion":
        return torsion(dims, axes[spec[0]])
    if label == "bend":
        axis, polarization, order = spec
        third = 3 - axis - polarization
        return block((dims[axes[axis]], dims[axes[third]]), "bend", (order,))
    return None


def _block_face(lengths, label: str, spec, axes) -> Face:
    """The face a block bulk mode actually moves."""
    dims = tuple(lengths[axes.index(axis)] for axis in range(3))
    if label == "axial":
        axis = axes[spec[0]]
        others = [value for value in range(3) if value != axis]
        # A free-free stretch moves both ends outward, so both end faces
        # radiate and the separation sets their retarded phase.
        return piston_pair(
            (dims[others[0]], dims[others[1]]), dims[axis], axis=axis,
        )
    special = _block_special_face(label, spec, dims, axes)
    if special is not None:
        return special
    return block((dims[axes[0]], dims[axes[1]]), "bend", (spec[0],))


def _block_families(mat, dims, grain_axis=None):
    lengths, axes = block_axes(dims, grain_axis)
    face_axes = axes if grain_axis is not None else (0, 1, 2)
    modes = _block_modes(mat, dims, grain_axis)
    frequencies = np.asarray([hz for _, hz, _ in modes], dtype=float)
    labels = tuple(label for label, _, _ in modes)
    faces = tuple(
        _block_face(lengths, label, spec, face_axes)
        for label, _, spec in modes
    )
    return frequencies, labels, faces


def _block_modes(mat, dims, grain_axis):
    if grain_axis is None:
        return _block_mode_specs(mat, dims)
    return _block_mode_specs(mat, dims, grain_axis=grain_axis)


def _sphere_families(mat, radius):
    shear = mat.wave_speed_m_s / math.sqrt(2.0 * (1.0 + mat.poisson))
    frequencies = (shear * np.sqrt((_SPHERE_ORDERS - 1)
                                   * (_SPHERE_ORDERS + 2))
                   / (2.0 * PI * radius))
    labels = tuple("spheroidal" for _ in _SPHERE_ORDERS)
    faces = tuple(
        sphere(radius, (int(order),)) for order in _SPHERE_ORDERS
    )
    return frequencies, labels, faces


def _mass(mat, spec: ElementSpec) -> float:
    x, y, z = spec.dims_m
    if spec.solid_basis == "sphere":
        return mat.density_kg_m3 * 4.0 * PI * x ** 3 / 3.0
    return mat.density_kg_m3 * x * y * z


def _area(spec: ElementSpec) -> float:
    x, y, _ = spec.dims_m
    if spec.solid_basis == "sphere":
        return PI * x * x
    return x * y


def _damping(mat, frequencies: np.ndarray) -> np.ndarray:
    eta = (mat.loss_factor_eta
           * (np.maximum(frequencies, 1.0) / 250.0) ** mat.eta_freq_exp)
    return np.maximum(eta, _MIN_ETA)


def _radiation(frequencies: np.ndarray, masses: np.ndarray,
               area: float) -> np.ndarray:
    ka = 2.0 * PI * frequencies * math.sqrt(area / PI) / C_AIR
    sigma = ka * ka / (1.0 + ka * ka)
    return AIR_IMPEDANCE * area * sigma / masses


def _port_map(masses: np.ndarray) -> np.ndarray:
    return np.ones((masses.size, 1)) / np.sqrt(masses)[:, None]


def _kept_port_maps(spec: ElementSpec, faces, labels, frequencies,
                    masses) -> dict:
    """Point rows: the family's coupling when the scene states one."""
    drive = spec.drive
    if drive is None:
        return {port.id: _port_map(masses) for port in spec.ports}
    weights = mode_weights(drive, labels, faces, frequencies)
    coupling = point_coupling(drive, weights)
    return point_maps(spec.ports, faces, coupling)


def _solid_aperture(spec: ElementSpec, faces, frequencies, masses):
    rows = aperture_rows(faces, frequencies, masses)
    if spec.drive is not None:
        return grouped_aperture(faces, frequencies, masses)
    if spec.solid_basis == "sphere":
        return face_aperture(disk_piston(spec.dims_m[0]), rows)
    return face_aperture(piston(spec.dims_m), rows)


def build_solid(spec: ElementSpec) -> ComponentModel:
    """Compile a solid body into its bulk mode coordinates."""
    mat = resolve_si_material(spec.material)
    if (spec.solid_basis, spec.vector_traction) == ("sphere", True):
        from .sphere_vector import build_sphere
        return build_sphere(spec, mat, _mass(mat, spec))
    if spec.solid_basis == "sphere":
        frequencies, labels, faces = _sphere_families(mat, spec.dims_m[0])
    else:
        frequencies, labels, faces = _block_families(
            mat, spec.dims_m, spec.grain_axis,
        )
    mass = _mass(mat, spec)
    masses = np.full(frequencies.size, mass / 2.0)
    damping = _damping(mat, frequencies)
    resistance = _radiation(frequencies, masses, _area(spec))
    count = min(spec.max_modes, frequencies.size)
    order = np.argsort(frequencies, kind="stable")[:count]
    kept_labels = tuple(labels[index] for index in order)
    kept_faces = tuple(faces[index] for index in order)
    maps = _kept_port_maps(spec, kept_faces, kept_labels,
                           frequencies[order], masses[order])
    aperture = _solid_aperture(
        spec, kept_faces, frequencies[order], masses[order])
    component = ComponentModel(
        element_id=spec.id,
        kind="solid",
        M=np.eye(count),
        K=np.diag((2.0 * PI * frequencies[order]) ** 2),
        damping_eta=damping[order],
        port_maps=maps,
        radiation_resistance=resistance[order],
        labels=kept_labels,
        material=mat,
        total_mass_kg=mass,
        aperture=aperture,
        faces=kept_faces,
        modal_inertia=tuple(mass_inertia(masses[index]) for index in order),
    )
    return _with_rigid_body(spec, component, mat, mass)


def _with_rigid_body(spec: ElementSpec, component: ComponentModel, mat,
                     mass: float) -> ComponentModel:
    """Add a solid's heave and rock coordinates when its scene asks."""
    if not spec.rigid_body:
        return component
    from .solid_rigid import with_rigid_body

    rigid_mass = spec.rigid_mass_kg or mass
    return with_rigid_body(component, spec, spec.dims_m, rigid_mass,
                           math.sqrt(mat.loss_factor_eta),
                           vector_traction=spec.vector_traction)
