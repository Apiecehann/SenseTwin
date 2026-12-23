"""Open cylindrical shell element: ring and axial wave families."""
from __future__ import annotations

import math

import numpy as np

import sensetwin.sensors.audio.pbr_engine.physics.graph.element_numeric as en

from ...core.constants import PI
from ...material.si.catalog import resolve_si_material
from ..bodies import BodyGeometrySpec
from ..faces import aperture, wall
from ..modal.shell import _shell_modes
from ..radiation import SurfaceAperture
from .drive_calibration import mode_weights, point_coupling, point_maps
from .inertia import mass_inertia
from .model import ComponentModel
from .parallel_damping import with_parallel_damping
from .spec import ElementSpec

_SUPPORT = {
    "clamped": "edge_clamped",
    "simply_supported": "free",
    "free": "free",
}



def _shell_geometry(mat, spec: ElementSpec) -> BodyGeometrySpec:
    radius, height, gauge = spec.dims_m
    support = _SUPPORT.get(spec.boundary)
    if support is None:
        raise ValueError(
            f"shell {spec.id!r} does not support {spec.boundary!r}"
        )
    mass = mat.density_kg_m3 * 2.0 * PI * radius * height * gauge
    return BodyGeometrySpec(
        mat.name, "open_cyl_vessel", mass, (radius, height, gauge), gauge,
        support,
    )


def _point_shape(port, height: float, order: int, axial: bool) -> float:
    theta = math.atan2(port.position[1], port.position[0])
    shape = math.cos(order * theta)
    if axial:
        z = min(max(port.position[2] / height, 0.0), 1.0)
        shape *= math.sin(PI * z)
    return shape


def _ring_port_map(port, height: float, masses: np.ndarray) -> np.ndarray:
    angles = 2.0 * PI * np.arange(port.samples) / port.samples
    z = min(max(port.position[2] / height, 0.0), 1.0)
    values = [np.cos(n * angles) * (math.sin(PI * z) if axial else 1.0)
              for axial in (False, True)
              for n in range(2, 2 + len(masses) // 2)]
    return np.asarray(values, dtype=float) / np.sqrt(masses)[:, None]


def _port_map(port, spec: ElementSpec, masses: np.ndarray) -> np.ndarray:
    _, height, _ = spec.dims_m
    if port.kind == "point":
        columns = [_point_shape(port, height, n, axial)
                   for axial in (False, True)
              for n in range(2, 2 + len(masses) // 2)]
        values = np.asarray(columns, dtype=float)[:, None]
        return en.scaled(values, en.coupling(1., masses))
    if port.kind == "ring":
        return _ring_port_map(port, height, masses)
    raise ValueError(f"shell port {port.id!r} must be point or ring")


def _aperture(spec: ElementSpec, ring: np.ndarray, axial: np.ndarray,
              masses: np.ndarray) -> SurfaceAperture:
    """Project the ring and axial families onto the cylinder's wall."""
    radius, height, _ = spec.dims_m
    orders = range(2, 2 + len(ring))
    families = ([(order, False) for order in orders]
                + [(order, True) for order in orders])
    frequencies = np.concatenate((ring, axial))
    rows = [((order, int(axial_family)), float(frequency), float(mass))
            for (order, axial_family), frequency, mass
            in zip(families, frequencies, masses)]
    return aperture(wall(radius, height), rows)


def _driven_maps(spec: ElementSpec, faces, labels, frequencies,
                 masses: np.ndarray) -> dict:
    """Point rows as the family's pickup, ring rows as their own average."""
    weights = mode_weights(spec.drive, labels, faces, frequencies)
    coupling = point_coupling(spec.drive, weights)
    calibrated = point_maps(spec.ports, faces, coupling)
    return {
        port.id: (calibrated[port.id] if port.kind == "point"
                  else _port_map(port, spec, masses))
        for port in spec.ports
    }


def build_shell(spec: ElementSpec) -> ComponentModel:
    """Compile an open cylinder into ring and axial wave coordinates."""
    mat = resolve_si_material(spec.material)
    geom = _shell_geometry(mat, spec)
    ring, axial, ring_mass, _ = _shell_modes(mat, geom, None)
    if spec.max_modes is not None:
        pairs = max(1, spec.max_modes // 2)
        ring, axial = ring[:pairs], axial[:pairs]
    frequencies = np.concatenate((ring, axial))
    masses = np.concatenate((
        np.full(ring.size, ring_mass),
        np.full(axial.size, ring_mass/2.0),
    ))
    damping = en.damping(mat, frequencies)
    area = 2.0 * PI * spec.dims_m[0] * spec.dims_m[1] / 4.0
    radius, height, _ = spec.dims_m
    labels = tuple(["shell"] * len(ring) + ["axial_shell"] * len(axial))
    faces = tuple(
        wall(radius, height, (int(order), axial_family))
        for axial_family in (0, 1)
        for order in range(2, 2 + len(ring))
    )
    if spec.drive is None:
        port_maps = {port.id: _port_map(port, spec, masses)
                     for port in spec.ports}
    else:
        port_maps = _driven_maps(spec, faces, labels, frequencies,
                                 masses)
    return ComponentModel(
        element_id=spec.id,
        kind="shell",
        M=np.eye(len(frequencies)),
        K=en.stiffness(frequencies),
        damping_eta=with_parallel_damping(
            spec, damping, frequencies, masses),
        port_maps=port_maps,
        radiation_resistance=en.radiation(frequencies, area),
        labels=labels,
        material=mat,
        total_mass_kg=geom.mass_kg,
        aperture=_aperture(spec, ring, axial, masses),
        faces=faces,
        modal_inertia=tuple(mass_inertia(value) for value in masses),
    )
