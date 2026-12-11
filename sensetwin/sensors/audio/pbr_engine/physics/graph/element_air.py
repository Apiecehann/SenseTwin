"""Lumped low-frequency air cavity: piston and first axial Ritz coordinates."""
from __future__ import annotations

import numpy as np

from ...core.constants import C_AIR, PI, RHO_AIR
from ..faces import piston
from .inertia import mass_inertia
from .model import ComponentModel
from .spec import ElementSpec

_AIR_DAMPING = 0.002


def _ports(spec: ElementSpec) -> dict[str, np.ndarray]:
    maps: dict[str, np.ndarray] = {}
    for port in spec.ports:
        if port.kind not in {"area", "volume"}:
            raise ValueError(
                f"air_volume {spec.id!r} port {port.id!r} "
                "must be area or volume"
            )
        maps[port.id] = np.asarray([[1.0], [0.0]])
    return maps


def build_air(spec: ElementSpec) -> ComponentModel:
    """Compile a sealed cavity into a two-coordinate Ritz model."""
    length, width, height = spec.dims_m
    area = length * width
    volume = area * height
    air_mass = RHO_AIR * volume
    bulk = RHO_AIR * C_AIR ** 2 * area / height
    mass = air_mass * np.asarray([[1.0 / 3.0, 1.0 / PI],
                                  [1.0 / PI, 0.5]])
    stiffness = np.diag([bulk, bulk * PI ** 2 / 2.0])
    return ComponentModel(
        element_id=spec.id,
        kind="air_volume",
        M=mass,
        K=stiffness,
        damping_eta=np.full(2, _AIR_DAMPING),
        port_maps=_ports(spec),
        radiation_resistance=np.zeros(2),
        labels=("air_piston", "air_axial"),
        material=None,
        total_mass_kg=air_mass,
        faces=(piston((length, width)), piston((length, width))),
        modal_inertia=tuple(
            mass_inertia(value) for value in np.diag(mass)
        ),
    )
