"""Wire a plate's static constraint modes into its component model.

``constraint_modes`` states what the boundary coordinate is; this module
states where it enters. It appends one mass-normalized coordinate per named
boundary line port, couples it to the plate's own modal coordinates through
the condensed mass, and extends every port map by that coordinate's motion.
An element with no named boundary port never reaches this module, so the
component the assembler builds is the one it always built.
"""
from __future__ import annotations

import math

import numpy as np

from ...material.si.prior import SIMaterialPrior
from ..bodies import BodyGeometrySpec
from ..faces import ON_AXIS, panel
from ..modal.plate import _plate_area_mean, _plate_is_clamped
from .boundary_aperture import boundary_aperture
from .constraint_modes import (
    boundary_modes,
    named_ports,
    settlement_mean,
    settlement_value,
)
from .element_plate import (
    _back,
    _line_points,
    _material_damping,
    _plate_phi,
    _ring_points,
)
from .inertia import mass_inertia
from .numeric import run
from .model import ComponentModel, VectorPortMap
from .spec import AssemblySpecError, ElementSpec, PortSpec


def _sample_points(port: PortSpec) -> np.ndarray:
    """The plate points a port samples, as its own port map does."""
    if port.kind == "ring":
        return _ring_points(port, port.samples)
    if port.kind == "line":
        return _line_points(port)
    return np.asarray([port.position], dtype=float)


def _interior(geom, rows, coupling, column, shape_at) -> float:
    """The constraint mode's interior part, in one port's convention."""
    return sum(
        coupling[index, column] * shape_at(index) / math.sqrt(rows[index][3])
        for index in range(len(rows))
    )


def _port_row(port, geom, dims, clamped, edge, correction, rows, column,
              scale, grid) -> np.ndarray:
    """One boundary coordinate's motion at one existing port."""
    U, V, weights = grid
    if port.kind == "area":
        value = settlement_mean(edge, clamped, dims, U, V, weights)
        value += _interior(geom, rows, correction, column, lambda index:
                           _plate_area_mean(geom, rows[index][0],
                                            rows[index][1]))
        return np.asarray([[value / scale]])
    points = _sample_points(port)
    value = settlement_value(edge, clamped, dims, points)
    value += _interior(geom, rows, correction, column, lambda index:
                       _plate_phi(geom, points, rows[index][0],
                                  rows[index][1]))
    return (value / scale)[None, :]


def _matrices(component: ComponentModel, modes, rows, coupling,
              require_stiffness: bool = True):
    """The component's matrices with the boundary block appended."""
    total = component.M.shape[0]
    scale = np.diag(modes.mass)
    if np.any(~np.isfinite(scale)) or np.any(scale <= 0.0):
        raise ValueError("A boundary constraint coordinate has no mass")
    if require_stiffness and np.any(np.diag(modes.stiffness) <= 0.0):
        raise ValueError("A boundary constraint coordinate has no stiffness")
    count = scale.size
    size = total + count
    result = run(835, [total, count, len(rows)], count + 2*size*size,
                 component.M, component.K, modes.mass, modes.stiffness,
                 coupling)
    mass, stiffness = result[count:].reshape(2, size, size)
    return mass, stiffness, result[:count]


def _maps(component: ComponentModel, spec: ElementSpec, geom,
          clamped, modes, ports, rows, scale) -> dict:
    """Every port map with the boundary coordinates' rows appended."""
    return {
        port.id: np.vstack((
            component.port_maps[port.id],
            np.vstack([
                _port_row(port, geom, spec.dims_m, clamped,
                          modes.edges[column], modes.correction, rows,
                          column, scale[column], modes.grid)
                for column in range(len(ports))
            ]),
        ))
        for port in spec.ports
    }


def _extended_vector_maps(component: ComponentModel, count: int) -> dict:
    """Keep physical vector channels aligned with appended boundary DOFs."""
    def extend(columns):
        if columns is None:
            return None
        return np.vstack((columns, np.zeros((count, 3))))

    return {
        port_id: VectorPortMap(
            extend(mapping.columns), mapping.frame, extend(mapping.angular))
        for port_id, mapping in component.vector_port_maps.items()
    }


def _boundary_label(port: PortSpec) -> str:
    """A readable coordinate label distinguishing local points from lines."""
    prefix = "plate_contact" if port.kind == "point" else "plate_edge"
    return f"{prefix}_{port.id}"


def _extended(values, extra):
    """A per-coordinate tuple with the boundary coordinates appended.

    An element that states a tuple for every coordinate keeps one; an element
    that states none keeps none, because a partial statement is not a
    statement.
    """
    return values + extra if values else ()


def _boundary_face(spec, geom, clamped):
    """The panel surface every boundary coordinate moves."""
    return panel(
        geom.dims_m, (), "clamped" if clamped else "supported",
        receiver=spec.face_receiver or ON_AXIS, back=_back(spec, geom),
        position=spec.face_position, normal=spec.face_normal,
    )


def _aperture(component, spec, geom, clamped, modes, rows, scale):
    """Extend the plate aperture by the condensed boundary fields."""
    if component.aperture is None:
        return None
    hint = float(np.max(np.sqrt(np.diag(modes.stiffness)) / scale)
                 / (2.0 * math.pi))
    return boundary_aperture(
        component.aperture, spec.dims_m, modes.edges, modes.correction,
        rows, np.diag(modes.mass), hint,
        spec.face_receiver or ON_AXIS, _back(spec, geom),
        spec.face_position, spec.face_normal, clamped,
    )


def _boundary_ports(spec: ElementSpec, named: frozenset[str]):
    ports = named_ports(spec, named)
    frames = tuple(port for port in spec.ports
                   if port.kind == "frame_line" and port.id in named)
    if frames and ports:
        raise AssemblySpecError(
            f"plate {spec.id!r}: frame_line and legacy boundary line/point "
            "coordinates cannot be mixed on one panel"
        )
    return ports, frames


def with_boundary_coordinates(spec: ElementSpec, component: ComponentModel,
                              geom: BodyGeometrySpec, mat: SIMaterialPrior,
                              rows, named: frozenset[str]) -> ComponentModel:
    """Append static coordinates for frame edges or legacy line/point ports."""
    ports, frames = _boundary_ports(spec, named)
    if frames:
        from .frame_boundary_coordinates import (
            with_frame_boundary_coordinates,
        )

        return with_frame_boundary_coordinates(
            spec, component, geom, mat, rows, frames)
    if not ports:
        return component
    clamped = _plate_is_clamped(geom)
    modes = boundary_modes(spec, geom, mat, rows, ports)
    M, K, scale = _matrices(component, modes, rows, modes.coupling)
    maps = _maps(component, spec, geom, clamped, modes, ports, rows, scale)
    count = len(ports)
    face = _boundary_face(spec, geom, clamped)
    damping = _material_damping(mat, np.sqrt(np.diag(K))[-count:]
                               / (2.0 * math.pi))
    return ComponentModel(
        element_id=component.element_id,
        kind=component.kind,
        M=M,
        K=K,
        damping_eta=np.r_[component.damping_eta, damping],
        port_maps=maps,
        radiation_resistance=np.r_[component.radiation_resistance,
                                   np.zeros(count)],
        labels=component.labels + tuple(
            _boundary_label(port) for port in ports),
        material=component.material,
        total_mass_kg=component.total_mass_kg,
        aperture=_aperture(component, spec, geom, clamped, modes, rows, scale),
        faces=_extended(component.faces, (face,) * count),
        wavenumbers=_extended(component.wavenumbers, (None,) * count),
        modal_inertia=_extended(
            component.modal_inertia,
            tuple(mass_inertia(value) for value in np.diag(modes.mass)),
        ),
        vector_port_maps=_extended_vector_maps(component, count),
    )
