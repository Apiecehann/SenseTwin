"""A rigid rectangular frame's heave and two in-plane tilts."""
from __future__ import annotations

import numpy as np

from ...material.si.catalog import resolve_si_material
from .inertia import mass_inertia
from .model import ComponentModel
from .spec import ElementSpec

_MIN_ETA = 1.0e-5
_LABELS = ("frame_heave", "frame_tilt_x", "frame_tilt_y")


def _segments(spec: ElementSpec):
    width, height, _ = spec.dims_m
    return (
        ((0.0, -height / 2.0), (width, (1.0, 0.0))),
        ((0.0, height / 2.0), (width, (1.0, 0.0))),
        ((-width / 2.0, 0.0), (height, (0.0, 1.0))),
        ((width / 2.0, 0.0), (height, (0.0, 1.0))),
    )


def _shapes(points, dims):
    points = np.atleast_2d(points)
    return np.column_stack((
        np.ones(len(points)),
        2.0 * points[:, 0] / dims[0],
        2.0 * points[:, 1] / dims[1],
    ))


def _mass_matrix(spec, mat):
    nodes, weights = np.polynomial.legendre.leggauss(16)
    section = spec.section_area_m2
    if section is None:
        section = spec.dims_m[2] ** 2
    mass = np.zeros((3, 3))
    for origin, (length, direction) in _segments(spec):
        offset = (nodes[:, None] * direction) * length / 2.0
        points = np.asarray(origin) + offset
        shape = _shapes(points, spec.dims_m)
        weight = weights * length / 2.0
        mass += section * shape.T @ (weight[:, None] * shape)
    return mat.density_kg_m3 * mass


def _port_map(port, dims, scale):
    direction = np.asarray(port.direction[:2], dtype=float)
    unit = direction / np.linalg.norm(direction)
    offsets = ((np.arange(port.samples) + 0.5) / port.samples - 0.5)
    points = np.asarray(port.position[:2]) + offsets[:, None] * (
        float(port.length_m) * unit)
    return (_shapes(points, dims) / scale).T


def _expected_ports(dims):
    width, height, _ = dims
    return {
        "bottom": ((0.0, -height / 2.0, 0.0), width, (1.0, 0.0, 0.0)),
        "top": ((0.0, height / 2.0, 0.0), width, (1.0, 0.0, 0.0)),
        "left": ((-width / 2.0, 0.0, 0.0), height, (0.0, 1.0, 0.0)),
        "right": ((width / 2.0, 0.0, 0.0), height, (0.0, 1.0, 0.0)),
    }


def _matches(port, expected) -> bool:
    position, length, direction = expected
    return (port.kind == "line" and port.position == position
            and port.length_m == length and port.direction == direction)


def _matching_ports(ports, expected) -> None:
    for name, port in ports.items():
        if not _matches(port, expected[name]):
            raise ValueError(f"frame port {name!r} does not match its edge")


def validate_frame(spec: ElementSpec) -> None:
    expected = _expected_ports(spec.dims_m)
    ports = {port.id: port for port in spec.ports}
    if set(ports) != set(expected):
        raise ValueError("A frame needs its four named full-edge line ports")
    _matching_ports(ports, expected)


def build_frame(spec: ElementSpec) -> ComponentModel:
    """Compile the frame's three mass-normalized rigid coordinates."""
    validate_frame(spec)
    mat = resolve_si_material(spec.material)
    physical = _mass_matrix(spec, mat)
    scale = np.sqrt(np.diag(physical))
    maps = {port.id: _port_map(port, spec.dims_m, scale)
            for port in spec.ports}
    mass = float(np.sum(physical[0]))
    return ComponentModel(
        element_id=spec.id,
        kind="frame",
        M=np.eye(3),
        K=np.zeros((3, 3)),
        damping_eta=np.full(3, _MIN_ETA),
        port_maps=maps,
        radiation_resistance=np.zeros(3),
        labels=_LABELS,
        material=mat,
        total_mass_kg=mass,
        aperture=None,
        faces=(None,) * 3,
        modal_inertia=tuple(
            mass_inertia(value) for value in np.diag(physical)
        ),
    )
