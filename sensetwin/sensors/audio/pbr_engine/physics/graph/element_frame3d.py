"""Rigid or elastic three-dimensional rectangular frame element."""
from __future__ import annotations

import numpy as np

from ...material.si.catalog import resolve_si_material
from .frame3d_geometry import beam_for_port, beams, edges
from .frame3d_aperture import FrameAperture
from .frame3d_math import (
    normalization,
    normalized_map,
    rigid_field,
    rigid_mass,
    section_area,
)
from .inertia import mass_inertia
from .model import ComponentModel
from .spec import ElementSpec

_MIN_ETA = 1.0e-5
_LABELS = ("frame_tx", "frame_ty", "frame_tz",
           "frame_rot_x", "frame_rot_y", "frame_rot_z")


def _port_signature(port):
    return (port.position, port.normal, port.direction, port.length_m)


def _matching_ports(ports, expected) -> None:
    for name, port in ports.items():
        if _port_signature(port) != _port_signature(expected[name]):
            raise ValueError(f"frame3d port {name!r} does not match its edge")


def _validate_port_kind(spec: ElementSpec) -> None:
    kind = {True: "frame_line", False: "line"}[spec.elastic_frame]
    if any(port.kind != kind for port in spec.ports):
        raise ValueError("frame3d port kind does not match its elastic mode")


def validate_frame3d(spec: ElementSpec) -> None:
    """Require one matching full-edge interface for every box face."""
    expected = {edge.port_id: edge.frame for edge in edges(spec.dims_m)}
    ports = {port.id: port for port in spec.ports}
    if set(ports) != set(expected):
        raise ValueError("A frame3d needs its 24 named full-edge line ports")
    _validate_port_kind(spec)
    _matching_ports(ports, expected)


def _port_map(port, spec):
    beam = beam_for_port(port, spec.dims_m)
    offsets = ((np.arange(port.samples) + 0.5) / port.samples - 0.5)
    points = (np.asarray(port.position)
              + offsets[:, None] * port.length_m
              * np.asarray(port.direction))
    fields = rigid_field(points, max(spec.dims_m))
    normal = np.asarray(port.normal, dtype=float)
    return np.einsum("a,nai->in", normal, fields)


def _rigid_frame(spec: ElementSpec, mat) -> ComponentModel:
    physical = rigid_mass(spec, mat)
    _, inverse, effective = normalization(physical)
    maps = {port.id: normalized_map(_port_map(port, spec), inverse)
            for port in spec.ports}
    mass = mat.density_kg_m3 * section_area(spec) * sum(
        beam[2] for beam in beams(spec.dims_m))
    return ComponentModel(
        element_id=spec.id,
        kind="frame3d",
        M=np.eye(6),
        K=np.zeros((6, 6)),
        damping_eta=np.full(6, _MIN_ETA),
        port_maps=maps,
        radiation_resistance=np.zeros(6),
        labels=_LABELS,
        material=mat,
        total_mass_kg=mass,
        aperture=FrameAperture(spec, 6, inverse, rigid=True),
        faces=(None,) * 6,
        modal_inertia=tuple(
            mass_inertia(value) for value in effective
        ),
    )


def build_frame3d(spec: ElementSpec) -> ComponentModel:
    """Compile the opt-in rigid cage or its full elastic rail model."""
    validate_frame3d(spec)
    if spec.elastic_frame:
        from .frame3d_beam import build_elastic_frame

        return build_elastic_frame(spec)
    return _rigid_frame(spec, resolve_si_material(spec.material))
