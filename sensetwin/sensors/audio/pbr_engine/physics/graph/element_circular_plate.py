"""Circular plate planform: axisymmetric floor modes."""
from __future__ import annotations

import math

import numpy as np

from ...core.constants import AIR_IMPEDANCE, C_AIR, PI
from ...material.si.catalog import resolve_si_material
from ..modal.plate import _plate_scale
from .model import ComponentModel
from .spec import ElementSpec
from ..radiation import CircularPlateAperture

_ROOTS = {
    "simply_supported": (4.98, 13.94),
    "clamped": (10.22, 21.26),
}
_AREA_MEANS = {
    "simply_supported": (0.5, -1.0 / 6.0),
    "clamped": (1.0 / 3.0, 0.0),
}
_MIN_ETA = 1.0e-5


def _clamped_shape(index: int, x: float) -> float:
    base = (1.0 - x * x) ** 2
    return base if index == 0 else base * (1.0 - 4.0 * x * x)


def _simply_shape(index: int, x: float) -> float:
    if index == 0:
        return 1.0 - x * x
    return 1.0 - 5.0 * x * x + 4.0 * x ** 4


_SHAPES = {
    "clamped": _clamped_shape,
    "simply_supported": _simply_shape,
}


def _shape(index: int, radius_ratio: float, boundary: str) -> float:
    x = min(max(radius_ratio, 0.0), 1.0)
    return _SHAPES[boundary](index, x)


def _modal_mass(mat, radius: float, thickness: float) -> float:
    return mat.density_kg_m3 * PI * radius * radius * thickness / 3.0


def _point_map(port, radius: float, mass: float, count: int,
               boundary: str):
    radial = math.hypot(port.position[0], port.position[1]) / radius
    column = [_shape(index, radial, boundary) / math.sqrt(mass)
              for index in range(count)]
    return np.asarray(column, dtype=float)[:, None]


def _area_map(port, radius: float, mass: float, count: int,
              boundary: str):
    column = [_AREA_MEANS[boundary][index] / math.sqrt(mass)
              for index in range(count)]
    return np.asarray(column, dtype=float)[:, None]


def _ring_map(port, radius: float, mass: float, count: int,
              boundary: str):
    radial = port.radius_m / radius
    column = [_shape(index, radial, boundary) for index in range(count)]
    return np.repeat(
        np.asarray(column, dtype=float)[:, None], port.samples, axis=1
    ) / math.sqrt(mass)


_PORT_MAPS = {
    "point": _point_map,
    "area": _area_map,
    "ring": _ring_map,
}


def _port_map(port, radius: float, mass: float, count: int,
              boundary: str):
    function = _PORT_MAPS.get(port.kind)
    if function is None:
        raise ValueError(
            f"circular plate port {port.id!r} does not support {port.kind!r}"
        )
    return function(port, radius, mass, count, boundary)


def _damping(mat, frequencies: np.ndarray) -> np.ndarray:
    eta = (mat.loss_factor_eta
           * (np.maximum(frequencies, 1.0) / 250.0) ** mat.eta_freq_exp)
    return np.maximum(eta, _MIN_ETA)


def _radiation(radius: float, frequencies: np.ndarray) -> np.ndarray:
    area = PI * radius * radius
    ka = 2.0 * PI * frequencies * radius / C_AIR
    sigma = ka * ka / (1.0 + ka * ka)
    return AIR_IMPEDANCE * area * sigma


def build_circular_plate(spec: ElementSpec) -> ComponentModel:
    """Compile the circular planform of a plate element."""
    roots = _ROOTS.get(spec.boundary)
    if roots is None:
        raise ValueError(
            f"circular plate {spec.id!r} does not support "
            f"{spec.boundary!r}"
        )
    mat = resolve_si_material(spec.material)
    radius = spec.dims_m[0]
    thickness = spec.thickness_m or spec.dims_m[2]
    count = min(spec.max_modes, len(roots))
    scale = _plate_scale(mat, thickness)
    frequencies = np.asarray([
        root * scale / (2.0 * PI * radius * radius)
        for root in roots[:count]
    ])
    mass = _modal_mass(mat, radius, thickness)
    port_maps = {
        port.id: _port_map(
            port, radius, mass, count, spec.boundary
        )
        for port in spec.ports
    }
    aperture = CircularPlateAperture(
        radius,
        tuple((float(hz), float(mass)) for hz in frequencies),
        lambda index, ratio: _shape(index, ratio, spec.boundary),
    )
    return ComponentModel(
        element_id=spec.id,
        kind="plate",
        M=np.eye(count),
        K=np.diag((2.0 * PI * frequencies) ** 2),
        damping_eta=_damping(mat, frequencies),
        port_maps=port_maps,
        radiation_resistance=_radiation(radius, frequencies),
        labels=tuple(
            f"floor_axisymmetric_{index + 1}" for index in range(count)
        ),
        material=mat,
        total_mass_kg=mat.density_kg_m3 * PI * radius * radius * thickness,
        aperture=aperture,
    )
