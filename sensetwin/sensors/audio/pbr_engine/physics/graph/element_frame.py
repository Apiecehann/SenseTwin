"""A rigid rectangular frame's heave and two in-plane tilts."""
from __future__ import annotations

import numpy as np

import sensetwin.sensors.audio.pbr_engine.physics.graph.element_numeric as en

from ...material.si.catalog import resolve_si_material
from .inertia import mass_inertia
from .model import ComponentModel
from .spec import ElementSpec

_MIN_ETA = 1.0e-5
_LABELS = ("frame_heave", "frame_tilt_x", "frame_tilt_y")


def _shapes(points, dims):
    points = np.atleast_2d(points)
    xyz = np.column_stack((points[:, :2], np.zeros(len(points))))
    return en.rigid_head(dims, 1., 1., 1., xyz).T


def _mass_matrix(spec, mat):
    area = spec.section_area_m2
    if area is None:
        area = spec.dims_m[2] ** 2
    params = [*spec.dims_m[:2], area, mat.density_kg_m3]
    return np.diag(en.run(840, params, 3, []))


def _port_map(port, dims, masses):
    points = en.line(port, port.direction)
    return en.rigid_head(dims, *masses, points)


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
    scale = np.diag(physical)
    maps = {port.id: _port_map(port, spec.dims_m, scale)
            for port in spec.ports}
    mass = float(physical[0, 0])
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
