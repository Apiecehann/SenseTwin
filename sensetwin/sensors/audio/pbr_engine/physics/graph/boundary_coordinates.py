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
from ..modal.plate import _plate_area_mean, _plate_is_clamped
from .constraint_modes import (
    boundary_modes,
    named_ports,
    settlement_mean,
    settlement_value,
)
from .element_plate import (
    _line_points,
    _material_damping,
    _plate_phi,
    _ring_points,
)
from .model import ComponentModel
from .spec import ElementSpec, PortSpec


class _Quiet:
    """A plate aperture with a boundary coordinate that does not radiate.

    The boundary coordinate is the edge wave a junction drives. Its own
    surface motion is a boundary layer this module does not project onto the
    microphone, so it is quiet here; the radiation it does carry reaches the
    bank through the bending coordinates it is condensed against.
    """

    def __init__(self, base, count: int):
        self.base = base
        self.count = count

    def gain_at(self, frequency_hz: float) -> np.ndarray:
        return np.r_[self.base.gain_at(frequency_hz),
                     np.zeros(self.count, dtype=complex)]

    def gain_modal(self) -> np.ndarray:
        return np.r_[self.base.gain_modal(),
                     np.zeros(self.count, dtype=complex)]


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


def _port_row(port, geom, dims, clamped, edge, coupling, rows, column,
              scale, grid) -> np.ndarray:
    """One boundary coordinate's motion at one existing port."""
    U, V, weights = grid
    if port.kind == "area":
        value = settlement_mean(edge, clamped, U, V, weights)
        value += _interior(geom, rows, coupling, column, lambda index:
                           _plate_area_mean(geom, rows[index][0],
                                            rows[index][1]))
        return np.asarray([[value / scale]])
    points = _sample_points(port)
    value = settlement_value(edge, clamped, dims, points)
    value += _interior(geom, rows, coupling, column, lambda index:
                       _plate_phi(geom, points, rows[index][0],
                                  rows[index][1]))
    return (value / scale)[None, :]


def _matrices(component: ComponentModel, modes, rows, coupling):
    """The component's matrices with the boundary block appended."""
    total = component.M.shape[0]
    offset = total - len(rows)
    scale = np.sqrt(np.diag(modes.mass))
    if np.any(~np.isfinite(scale)) or np.any(scale <= 0.0):
        raise ValueError("A boundary constraint coordinate has no mass")
    if np.any(np.diag(modes.stiffness) <= 0.0):
        raise ValueError("A boundary constraint coordinate has no stiffness")
    count = scale.size
    pair = np.outer(scale, scale)
    M = np.zeros((total + count, total + count))
    M[:total, :total] = component.M
    M[offset:total, total:] = coupling / scale
    M[total:, offset:total] = (coupling / scale).T
    M[total:, total:] = modes.mass / pair
    K = np.zeros_like(M)
    K[:total, :total] = component.K
    K[total:, total:] = modes.stiffness / pair
    return M, K, scale


def _maps(component: ComponentModel, spec: ElementSpec, geom,
          clamped, modes, ports, rows, scale) -> dict:
    """Every port map with the boundary coordinates' rows appended."""
    return {
        port.id: np.vstack((
            component.port_maps[port.id],
            np.vstack([
                _port_row(port, geom, spec.dims_m, clamped,
                          modes.edges[column], modes.coupling, rows,
                          column, scale[column], modes.grid)
                for column in range(len(ports))
            ]),
        ))
        for port in spec.ports
    }


def _extended(values, extra):
    """A per-coordinate tuple with the boundary coordinates appended.

    An element that states a tuple for every coordinate keeps one; an element
    that states none keeps none, because a partial statement is not a
    statement.
    """
    return values + extra if values else ()


def with_boundary_coordinates(spec: ElementSpec, component: ComponentModel,
                              geom: BodyGeometrySpec, mat: SIMaterialPrior,
                              rows, named: frozenset[str]) -> ComponentModel:
    """Append one static constraint coordinate per named boundary line port."""
    ports = named_ports(spec, named)
    if not ports:
        return component
    clamped = _plate_is_clamped(geom)
    modes = boundary_modes(spec, geom, mat, rows, ports)
    M, K, scale = _matrices(component, modes, rows, modes.coupling)
    maps = _maps(component, spec, geom, clamped, modes, ports, rows, scale)
    count = len(ports)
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
            f"plate_edge_{port.id}" for port in ports),
        material=component.material,
        total_mass_kg=component.total_mass_kg,
        aperture=(_Quiet(component.aperture, count)
                  if component.aperture is not None else None),
        faces=_extended(component.faces, (None,) * count),
        wavenumbers=_extended(component.wavenumbers, ((0.0, 0.0),) * count),
        modal_mass_kg=_extended(component.modal_mass_kg,
                                tuple(np.diag(modes.mass))),
    )
