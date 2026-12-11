"""Open cylindrical shell element: ring and axial wave families."""
from __future__ import annotations

import math

import numpy as np

from ...core.constants import AIR_IMPEDANCE, C_AIR, PI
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
_ORDERS = np.arange(2, 7)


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


def _ring_port_map(port, height: float, ring_mass: float) -> np.ndarray:
    angles = 2.0 * PI * np.arange(port.samples) / port.samples
    z = min(max(port.position[2] / height, 0.0), 1.0)
    values = [np.cos(n * angles) * (math.sin(PI * z) if axial else 1.0)
              for axial in (False, True) for n in _ORDERS]
    return np.asarray(values, dtype=float) / math.sqrt(ring_mass)


def _port_map(port, spec: ElementSpec, ring_mass: float) -> np.ndarray:
    _, height, _ = spec.dims_m
    if port.kind == "point":
        columns = [_point_shape(port, height, n, axial)
                   for axial in (False, True) for n in _ORDERS]
        return np.asarray(columns, dtype=float)[:, None] / math.sqrt(ring_mass)
    if port.kind == "ring":
        return _ring_port_map(port, height, ring_mass)
    raise ValueError(f"shell port {port.id!r} must be point or ring")


def _aperture(spec: ElementSpec, ring: np.ndarray, axial: np.ndarray,
              ring_mass: float) -> SurfaceAperture:
    """Project the ring and axial families onto the cylinder's wall."""
    radius, height, _ = spec.dims_m
    families = ([(order, False) for order in _ORDERS]
                + [(order, True) for order in _ORDERS])
    frequencies = np.concatenate((ring, axial))
    rows = [((order, int(axial_family)), float(frequency), float(ring_mass))
            for (order, axial_family), frequency
            in zip(families, frequencies)]
    return aperture(wall(radius, height), rows)


def _driven_maps(spec: ElementSpec, faces, labels, frequencies,
                 ring_mass: float) -> dict:
    """Point rows as the family's pickup, ring rows as their own average."""
    weights = mode_weights(spec.drive, labels, faces, frequencies)
    coupling = point_coupling(spec.drive, weights)
    calibrated = point_maps(spec.ports, faces, coupling)
    return {
        port.id: (calibrated[port.id] if port.kind == "point"
                  else _port_map(port, spec, ring_mass))
        for port in spec.ports
    }


def build_shell(spec: ElementSpec) -> ComponentModel:
    """Compile an open cylinder into ring and axial wave coordinates."""
    mat = resolve_si_material(spec.material)
    geom = _shell_geometry(mat, spec)
    ring, axial, ring_mass, _ = _shell_modes(mat, geom, None)
    frequencies = np.concatenate((ring, axial))
    damping = np.maximum(mat.loss_factor_eta
                         * (np.maximum(frequencies, 1.0) / 250.0)
                         ** mat.eta_freq_exp, 1.0e-5)
    area = 2.0 * PI * spec.dims_m[0] * spec.dims_m[1] / 4.0
    ka = 2.0 * PI * frequencies * math.sqrt(area / PI) / C_AIR
    sigma = ka * ka / (1.0 + ka * ka)
    radius, height, _ = spec.dims_m
    labels = tuple(["shell"] * len(ring) + ["axial_shell"] * len(axial))
    faces = tuple(
        wall(radius, height, (int(order), axial_family))
        for axial_family in (0, 1)
        for order in _ORDERS
    )
    if spec.drive is None:
        port_maps = {port.id: _port_map(port, spec, ring_mass)
                     for port in spec.ports}
    else:
        port_maps = _driven_maps(spec, faces, labels, frequencies,
                                 ring_mass)
    return ComponentModel(
        element_id=spec.id,
        kind="shell",
        M=np.eye(len(frequencies)),
        K=np.diag((2.0 * PI * frequencies) ** 2),
        damping_eta=with_parallel_damping(
            spec, damping, frequencies, (ring_mass,) * len(frequencies)),
        port_maps=port_maps,
        radiation_resistance=AIR_IMPEDANCE * area * sigma,
        labels=labels,
        material=mat,
        total_mass_kg=geom.mass_kg,
        aperture=_aperture(spec, ring, axial, ring_mass),
        faces=faces,
        modal_inertia=(mass_inertia(ring_mass),) * len(frequencies),
    )
