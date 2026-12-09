"""Spherical-cap shell element: ring, axial and cap modes."""
from __future__ import annotations

import math

import numpy as np

from ...core.constants import AIR_IMPEDANCE, C_AIR, PI
from ...material.si.catalog import resolve_si_material
from ..bodies import BodyGeometrySpec
from ..modal.plate import _plate_scale
from ..modal.shell import _shell_modes
from ..radiation import SurfaceAperture, spherical_cap_surface
from .model import ComponentModel
from .spec import ElementSpec

_SUPPORT = {"free": "free", "clamped": "edge_clamped"}
_ORDERS = np.arange(2, 7)
_MIN_ETA = 1.0e-5


def _cap_radius(radius: float, height: float) -> float:
    return (radius * radius + height * height) / (2.0 * height)


def _geometry(mat, spec: ElementSpec) -> tuple[BodyGeometrySpec, float]:
    radius, height, thickness = spec.dims_m
    support = _SUPPORT.get(spec.boundary)
    if support is None:
        raise ValueError(
            f"cap {spec.id!r} does not support {spec.boundary!r}"
        )
    area = 2.0 * PI * _cap_radius(radius, height) * height
    mass = mat.density_kg_m3 * area * thickness
    geom = BodyGeometrySpec(
        mat.name, "thin_bowl_shell", mass,
        (radius, height, thickness), thickness, support,
    )
    return geom, area


def _families(mat, geom: BodyGeometrySpec,
              spec: ElementSpec) -> tuple:
    radius, height, thickness = spec.dims_m
    ring, axial, ring_mass, normal = _shell_modes(mat, geom, None)
    breath = (mat.wave_speed_m_s
              / (2.0 * PI * _cap_radius(radius, height)
                 * math.sqrt(1.0 - mat.poisson ** 2)))
    axisym = math.hypot(
        breath, _plate_scale(mat, thickness) / radius ** 2
    )
    frequencies = np.concatenate((ring, axial, [axisym]))
    masses = np.concatenate((
        np.full(ring.size, ring_mass),
        np.full(axial.size, ring_mass),
        [geom.mass_kg / 2.0],
    ))
    labels = (("shell",) * ring.size + ("axial_shell",) * axial.size
              + ("axisymmetric",))
    shapes = ([(n, "shell") for n in _ORDERS]
              + [(n, "axial_shell") for n in _ORDERS]
              + [(0, "axisymmetric")])
    return frequencies, masses, labels, normal, shapes


def _damping(mat, frequencies: np.ndarray) -> np.ndarray:
    eta = (mat.loss_factor_eta
           * (np.maximum(frequencies, 1.0) / 250.0) ** mat.eta_freq_exp)
    return np.maximum(eta, _MIN_ETA)


def _radiation(frequencies: np.ndarray, masses: np.ndarray,
               normal: float, area: float) -> np.ndarray:
    ka = 2.0 * PI * frequencies * math.sqrt(area / PI) / C_AIR
    sigma = ka * ka / (1.0 + ka * ka)
    resistance = AIR_IMPEDANCE * area * sigma / masses
    resistance[:-1] *= normal
    return resistance


def _point_map(port, spec: ElementSpec,
               masses: np.ndarray) -> np.ndarray:
    height = spec.dims_m[1]
    theta = math.atan2(port.position[1], port.position[0])
    z = min(max(port.position[2] / height, 0.0), 1.0)
    columns = [math.cos(order * theta) for order in _ORDERS]
    columns += [math.cos(order * theta) * math.sin(PI * z)
                for order in _ORDERS]
    columns.append(1.0)
    values = np.asarray(columns, dtype=float)[:, None]
    return values / np.sqrt(masses)[:, None]


def _ring_map(port, spec: ElementSpec,
              masses: np.ndarray) -> np.ndarray:
    height = spec.dims_m[1]
    angles = 2.0 * PI * np.arange(port.samples) / port.samples
    z = min(max(port.position[2] / height, 0.0), 1.0)
    values = [np.cos(order * angles) for order in _ORDERS]
    values += [np.cos(order * angles) * math.sin(PI * z)
               for order in _ORDERS]
    values.append(np.ones(port.samples))
    return np.asarray(values) / np.sqrt(masses)[:, None]


def _aperture(spec: ElementSpec, frequencies: np.ndarray,
              masses: np.ndarray, shapes: tuple) -> SurfaceAperture:
    """Project the cap's three mode families onto its curved surface."""
    radius, height, _ = spec.dims_m
    mid = math.atan(height / radius)
    # The cap is listened to off its axis: every ring lobe cancels exactly on
    # the axis, so an axial receiver would silence all but the breathing mode.
    receiver = (math.sin(mid), 0.0, 0.5 * height - math.cos(mid))
    nodes, weights = spherical_cap_surface(
        radius, height, float(np.max(frequencies))
    )

    def shape(index: int, points: np.ndarray) -> np.ndarray:
        order, family = shapes[index]
        if family == "axisymmetric":
            return np.ones(len(points), dtype=float)
        theta = np.arctan2(points[:, 1], points[:, 0])
        values = np.cos(order * theta)
        if family == "axial_shell":
            z = np.clip(points[:, 2] / height, 0.0, 1.0)
            values = values * np.sin(PI * z)
        return values

    rows = [(float(f), float(m)) for f, m in zip(frequencies, masses)]
    return SurfaceAperture(nodes, weights, rows, shape, receiver=receiver)


_PORT_MAPS = {"point": _point_map, "ring": _ring_map}


def _port_map(port, spec: ElementSpec,
              masses: np.ndarray) -> np.ndarray:
    function = _PORT_MAPS.get(port.kind)
    if function is None:
        raise ValueError(
            f"cap port {port.id!r} does not support {port.kind!r}"
        )
    return function(port, spec, masses)


def build_cap(spec: ElementSpec) -> ComponentModel:
    """Compile a spherical cap into ring, axial and cap coordinates."""
    mat = resolve_si_material(spec.material)
    geom, area = _geometry(mat, spec)
    frequencies, masses, labels, normal, shapes = _families(mat, geom, spec)
    damping = _damping(mat, frequencies)
    resistance = _radiation(frequencies, masses, normal, area)
    count = min(spec.max_modes, frequencies.size)
    order = np.argsort(frequencies, kind="stable")[:count]
    maps = {
        port.id: _port_map(port, spec, masses)[order]
        for port in spec.ports
    }
    return ComponentModel(
        element_id=spec.id,
        kind="cap",
        M=np.eye(count),
        K=np.diag((2.0 * PI * frequencies[order]) ** 2),
        damping_eta=damping[order],
        port_maps=maps,
        radiation_resistance=resistance[order],
        labels=tuple(labels[index] for index in order),
        material=mat,
        total_mass_kg=geom.mass_kg,
        aperture=_aperture(
            spec, frequencies[order], masses[order],
            tuple(shapes[index] for index in order),
        ),
    )
