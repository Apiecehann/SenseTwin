"""Open air column: the quarter-wave mode of a pipe closed at one end."""
from __future__ import annotations

import numpy as np

from ...core.constants import AIR_IMPEDANCE, C_AIR, PI, RHO_AIR
from .model import ComponentModel
from .spec import ElementSpec

_AIR_DAMPING = 0.002


def _effective_length(length: float, radius: float) -> float:
    # Open-end radiation adds 0.61 radii to the acoustic length.
    return length + 0.61 * radius


def build_air_column(spec: ElementSpec) -> ComponentModel:
    """Compile a one-end-closed pipe into one quarter-wave coordinate."""
    length, diameter, _ = spec.dims_m
    radius = diameter / 2.0
    effective = _effective_length(length, radius)
    area = PI * radius * radius
    frequency = C_AIR / (4.0 * effective)
    ka = 2.0 * PI * frequency * radius / C_AIR
    resistance = AIR_IMPEDANCE * area * ka * ka / (4.0 + ka * ka)
    maps = {port.id: np.ones((1, 1)) for port in spec.ports}
    return ComponentModel(
        element_id=spec.id,
        kind="air_column",
        M=np.eye(1),
        K=np.diag([(2.0 * PI * frequency) ** 2]),
        damping_eta=np.full(1, _AIR_DAMPING),
        port_maps=maps,
        radiation_resistance=np.asarray([resistance]),
        labels=("air_column",),
        material=None,
        total_mass_kg=RHO_AIR * area * length,
    )
