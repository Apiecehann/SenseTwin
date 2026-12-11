"""Spherical-cap shell element: ring, axial and cap modes."""
from __future__ import annotations

import math

import numpy as np

from ...core.constants import AIR_IMPEDANCE, C_AIR, PI
from ...material.si.catalog import resolve_si_material
from ..bodies import BodyGeometrySpec
from ..faces import aperture, cap
from ..modal.plate import _plate_scale
from ..modal.shell import _shell_modes, cap_lobe, cap_mean_square
from ..radiation import SurfaceAperture
from .drive_calibration import mode_weights, point_coupling, point_maps
from .inertia import mass_inertia
from .model import ComponentModel
from .spec import ElementSpec

_SUPPORT = {"free": "free", "clamped": "edge_clamped",
            "table_resting": "table_resting"}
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
    if spec.resting and support == "free":
        support = "table_resting"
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
    ring, axial, _, normal = _shell_modes(
        mat, geom, spec.support_material or None)
    breath = (mat.wave_speed_m_s
              / (2.0 * PI * _cap_radius(radius, height)
                 * math.sqrt(1.0 - mat.poisson ** 2)))
    axisym = math.hypot(
        breath, _plate_scale(mat, thickness) / radius ** 2
    )
    frequencies = np.concatenate((ring, axial, [axisym]))
    labels = (("shell",) * ring.size + ("axial_shell",) * axial.size
              + ("axisymmetric",))
    shapes = ([(n, "shell") for n in _ORDERS]
              + [(n, "axial_shell") for n in _ORDERS]
              + [(0, "axisymmetric")])
    masses = np.asarray([
        geom.mass_kg*cap_mean_square(
            int(order), family == "axial_shell", radius, height)
        for order, family in shapes
    ])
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
    radius, height, _ = spec.dims_m
    points = np.asarray([port.position], dtype=float)
    columns = [cap_lobe(order, False, radius, height, points)[0]
               for order in _ORDERS]
    columns += [cap_lobe(order, True, radius, height, points)[0]
                for order in _ORDERS]
    columns.append(1.0)
    values = np.asarray(columns, dtype=float)[:, None]
    return values / np.sqrt(masses)[:, None]


def _ring_points(port, spec: ElementSpec) -> np.ndarray:
    radius, height, _ = spec.dims_m
    angles = 2.0*PI*np.arange(port.samples)/port.samples
    ring_radius = port.radius_m or radius
    z = np.full(port.samples, port.position[2])
    return np.column_stack((
        ring_radius*np.cos(angles), ring_radius*np.sin(angles), z))


def _ring_map(port, spec: ElementSpec,
              masses: np.ndarray) -> np.ndarray:
    radius, height, _ = spec.dims_m
    points = _ring_points(port, spec)
    values = [cap_lobe(order, False, radius, height, points)
              for order in _ORDERS]
    values += [cap_lobe(order, True, radius, height, points)
               for order in _ORDERS]
    values.append(np.ones(port.samples))
    return np.asarray(values) / np.sqrt(masses)[:, None]


def _aperture(spec: ElementSpec, frequencies: np.ndarray,
              masses: np.ndarray, shapes: tuple) -> SurfaceAperture:
    """Project the cap's three mode families onto its curved surface."""
    radius, height, _ = spec.dims_m
    rows = [((int(order), int(family == "axial_shell")),
             float(frequency), float(mass))
            for (order, family), frequency, mass
            in zip(shapes, frequencies, masses)]
    return aperture(cap(radius, height), rows)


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
    kept_labels = tuple(labels[index] for index in order)
    radius, height, _ = spec.dims_m
    faces = tuple(
        cap(radius, height,
            (int(shapes[index][0]), int(shapes[index][1] == "axial_shell")))
        for index in order
    )
    port_maps = _driven_maps(spec, faces, kept_labels, frequencies[order],
                           masses, order)
    return ComponentModel(
        element_id=spec.id,
        kind="cap",
        M=np.eye(count),
        K=np.diag((2.0 * PI * frequencies[order]) ** 2),
        damping_eta=damping[order],
        port_maps=port_maps,
        radiation_resistance=resistance[order],
        labels=kept_labels,
        material=mat,
        total_mass_kg=geom.mass_kg,
        aperture=_aperture(
            spec, frequencies[order], masses[order],
            tuple(shapes[index] for index in order),
        ),
        faces=faces,
        modal_inertia=tuple(mass_inertia(masses[index]) for index in order),
    )


def _driven_maps(spec: ElementSpec, faces, labels, frequencies,
                 masses, order) -> dict:
    """Point rows as the family's pickup, ring rows as their own average."""
    if spec.drive is None:
        return {
            port.id: _port_map(port, spec, masses)[order]
            for port in spec.ports
        }
    weights = mode_weights(spec.drive, labels, faces, frequencies)
    coupling = point_coupling(spec.drive, weights)
    calibrated = point_maps(spec.ports, faces, coupling)
    return {
        port.id: (calibrated[port.id] if port.kind == "point"
                  else _port_map(port, spec, masses)[order])
        for port in spec.ports
    }
