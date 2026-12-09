"""Open cylindrical shell element: ring and axial wave families."""
from __future__ import annotations

import math

import numpy as np

from ...core.constants import AIR_IMPEDANCE, C_AIR, PI
from ...material.si.catalog import resolve_si_material
from ..bodies import BodyGeometrySpec
from ..modal.shell import _shell_modes
from ..radiation import SurfaceAperture, cylinder_surface
from .model import ComponentModel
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


def _port_map(port, spec: ElementSpec, ring_mass: float) -> np.ndarray:
    _, height, _ = spec.dims_m
    if port.kind == "point":
        columns = [_point_shape(port, height, n, axial)
                   for axial in (False, True) for n in _ORDERS]
        return np.asarray(columns, dtype=float)[:, None] / math.sqrt(ring_mass)
    if port.kind == "ring":
        angles = 2.0 * PI * np.arange(port.samples) / port.samples
        z = min(max(port.position[2] / height, 0.0), 1.0)
        values = [np.cos(n * angles) * (math.sin(PI * z) if axial else 1.0)
                  for axial in (False, True) for n in _ORDERS]
        return np.asarray(values, dtype=float) / math.sqrt(ring_mass)
    raise ValueError(f"shell port {port.id!r} must be point or ring")


def _aperture(spec: ElementSpec, ring: np.ndarray, axial: np.ndarray,
              ring_mass: float) -> SurfaceAperture:
    """Project the ring and axial families onto the cylinder's wall."""
    radius, height, _ = spec.dims_m
    families = ([(order, False) for order in _ORDERS]
                + [(order, True) for order in _ORDERS])
    frequencies = np.concatenate((ring, axial))

    def shape(index: int, points: np.ndarray) -> np.ndarray:
        order, axial_family = families[index]
        theta = np.arctan2(points[:, 1], points[:, 0])
        values = np.cos(order * theta)
        if axial_family:
            z = np.clip(points[:, 2] / height, 0.0, 1.0)
            values = values * np.sin(PI * z)
        return values

    max_hz = float(frequencies.max())
    nodes, weights = cylinder_surface(radius, height, max_hz)
    rows = [(float(f), ring_mass) for f in frequencies]
    # A wall is listened to broadside, at the middle of its height.
    return SurfaceAperture(
        nodes, weights, rows, shape, receiver=(1.0, 0.0, 0.5 * height),
    )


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
    port_maps = {port.id: _port_map(port, spec, ring_mass)
                 for port in spec.ports}
    return ComponentModel(
        element_id=spec.id,
        kind="shell",
        M=np.eye(len(frequencies)),
        K=np.diag((2.0 * PI * frequencies) ** 2),
        damping_eta=damping,
        port_maps=port_maps,
        radiation_resistance=AIR_IMPEDANCE * area * sigma,
        labels=tuple(["shell"] * len(ring) + ["axial_shell"] * len(axial)),
        material=mat,
        total_mass_kg=geom.mass_kg,
        aperture=_aperture(spec, ring, axial, ring_mass),
    )
