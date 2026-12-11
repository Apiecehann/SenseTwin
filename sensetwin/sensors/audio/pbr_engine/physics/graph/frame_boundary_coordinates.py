"""Append six static frame boundary coordinates per named plate edge."""
from __future__ import annotations

import math

import numpy as np

from ..faces import ON_AXIS
from ..modal.plate import _plate_is_clamped
from ..radiation import PlateAperture
from ..sided_kernel import sides_for
from .boundary_aperture import BoundaryAperture
from .boundary_coordinates import (
    _boundary_face,
    _extended,
    _matrices,
    _sample_points,
)
from .element_plate import _back, _material_damping
from .frame_boundary_modes import (
    CHANNELS,
    boundary_mean,
    boundary_trace,
    boundary_value,
    frame_boundary_modes,
)
from .inertia import mass_inertia
from .model import ComponentModel
from .plate_frame_line import frame_edge
from .pose import (
    face_group_normal,
    face_group_position,
    face_group_receiver,
)


def _port_row(port, geom, dims, clamped, modes, rows, column, scale):
    """One condensed frame boundary field sampled at an existing port."""
    edge = modes.edges[column // len(CHANNELS)]
    channel = column % len(CHANNELS)
    if port.kind == "area":
        value = boundary_mean(edge, channel, dims, geom, modes.grid,
                              modes.raw_correction, rows, column)
        return np.asarray([[value / scale]])
    points = _sample_points(port)
    value = boundary_value(edge, channel, dims, points, modes.raw_correction,
                           rows, column, clamped)
    return (value / scale)[None, :]


def _frame_rows(port, dims, clamped, modes, rows, column, scale):
    edge = modes.edges[column // len(CHANNELS)]
    channel = column % len(CHANNELS)
    target = frame_edge(port, dims)
    if (edge.axis, edge.side) != (target.axis, target.side):
        return np.zeros(3 * port.samples)
    trace = boundary_trace(edge, channel, dims, modes.raw_correction,
                           rows, column, clamped, target=target)
    return trace / scale


def _maps(component, spec, geom, clamped, modes, rows, scale):
    maps = {}
    for port in spec.ports:
        base = component.port_maps[port.id]
        if port.kind == "frame_line":
            extra = [_frame_rows(port, spec.dims_m, clamped, modes, rows,
                                 column, scale[column])
                     for column in range(len(scale))]
        else:
            extra = [_port_row(port, geom, spec.dims_m, clamped, modes,
                               rows, column, scale[column])
                     for column in range(len(scale))]
        extra = np.vstack(extra)
        maps[port.id] = np.vstack((base, modes.transform.T @ extra))
    return maps


def _finite_matrices(modes):
    finite = np.all((np.isfinite(modes.mass), np.isfinite(modes.stiffness)))
    if not finite:
        raise ValueError("Frame boundary matrices must be finite")


def _positive_mass(modes):
    if np.min(np.linalg.eigvalsh(modes.mass)) <= 0.0:
        raise ValueError("Frame boundary coordinates have no independent mass")


def _psd_stiffness(modes):
    stiffness = modes.stiffness
    tolerance = 1.0e-10 * max(1.0, float(np.max(np.abs(stiffness))))
    lowest = np.min(np.linalg.eigvalsh(stiffness))
    if lowest < -tolerance:
        raise ValueError(
            "Frame boundary stiffness must be positive semidefinite")


def _validate(modes):
    """Require positive boundary mass and positive-semidefinite stiffness."""
    _finite_matrices(modes)
    _positive_mass(modes)
    _psd_stiffness(modes)


def _field_matrix(modes, spec, rows, clamped, points):
    raw = []
    for column in range(len(modes.transform)):
        edge = modes.edges[column // len(CHANNELS)]
        channel = column % len(CHANNELS)
        raw.append(boundary_value(
            edge, channel, spec.dims_m, points, modes.raw_correction,
            rows, column, clamped))
    return modes.transform.T @ np.vstack(raw)


def _aperture(component, spec, geom, clamped, modes, masses, rows):
    """The base aperture plus one full-plate field per frame coordinate."""
    if component.aperture is None:
        return None
    frequency = np.sqrt(np.maximum(np.diag(modes.stiffness), 0.0)) / np.sqrt(
        masses)
    base = np.sqrt(np.maximum(np.diag(component.K), 0.0)) / (2.0 * math.pi)
    hint = max(float(np.max(frequency)) / (2.0 * math.pi),
               float(np.max(base)), 1.0)
    table = [(index, 0, hint, float(mass))
             for index, mass in enumerate(masses)]

    cache = {}

    def shape(points, index, _):
        key = id(points)
        if key not in cache:
            cache[key] = _field_matrix(modes, spec, rows, clamped, points)
        return cache[key][index]

    boundary = PlateAperture(
        spec.dims_m, table, shape,
        receiver=face_group_receiver(spec) or ON_AXIS,
        sides=sides_for(_back(spec, geom)),
        position=face_group_position(spec), normal=face_group_normal(spec),
    )
    return BoundaryAperture(component.aperture, boundary)


def _labels(ports):
    return tuple(f"plate_frame_condensed_{index}"
                 for index in range(len(ports) * len(CHANNELS)))


def with_frame_boundary_coordinates(spec, component: ComponentModel,
                                    geom, mat, rows, ports):
    """Append the six-coordinate static condensation of each frame edge."""
    modes = frame_boundary_modes(spec, geom, mat, rows, ports)
    return _extend(spec, component, geom, mat, rows, modes)


def _extend(spec, component, geom, mat, rows, modes):
    _validate(modes)
    M, K, scale = _matrices(component, modes, rows, modes.coupling,
                            require_stiffness=False)
    clamped = _plate_is_clamped(geom)
    frequencies = np.sqrt(np.maximum(np.diag(K), 0.0))[-len(scale):]
    frequencies /= 2.0 * math.pi
    damping = _material_damping(mat, frequencies)
    count = len(scale)
    face = _boundary_face(spec, geom, clamped)
    ports = tuple(edge.port for edge in modes.edges)
    return ComponentModel(
        element_id=component.element_id,
        kind=component.kind,
        M=M,
        K=K,
        damping_eta=np.r_[component.damping_eta, damping],
        port_maps=_maps(component, spec, geom, clamped, modes, rows, scale),
        radiation_resistance=np.r_[component.radiation_resistance,
                                   np.zeros(count)],
        labels=component.labels + _labels(ports),
        material=component.material,
        total_mass_kg=component.total_mass_kg,
        aperture=_aperture(component, spec, geom, clamped, modes,
                           np.diag(modes.mass), rows),
        faces=_extended(component.faces, (face,) * count),
        wavenumbers=_extended(component.wavenumbers, (None,) * count),
        modal_inertia=_extended(
            component.modal_inertia,
            tuple(mass_inertia(value) for value in np.diag(modes.mass)),
        ),
    )
