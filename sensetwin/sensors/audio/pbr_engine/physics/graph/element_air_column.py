"""Open air column: the quarter-wave mode of a pipe closed at one end."""
from __future__ import annotations

import numpy as np

from ...core.constants import AIR_IMPEDANCE, C_AIR, PI, RHO_AIR
from ..faces import disk_piston
from ..radiation import CircularPlateAperture
from .inertia import mass_inertia
from .model import ComponentModel
from .parallel_damping import with_parallel_damping
from .spec import ElementSpec

_AIR_DAMPING = 0.002
_UNIT_MASS = 1.0


def _effective_length(length: float, radius: float) -> float:
    # Open-end radiation adds 0.61 radii to the acoustic length.
    return length + 0.61 * radius


def _piston(index: int, radius_ratio: float) -> float:
    return 1.0


def _open_end_aperture(radius: float, frequency: float):
    """The mouth as a piston at the quarter-wave velocity antinode.

    The mode's phase is the pipe mode's own phase: the standing wave puts the
    open end at its velocity maximum, so the radiated pressure is the mouth
    velocity through the same aperture the panels use.
    """
    return CircularPlateAperture(
        radius, [(frequency, _UNIT_MASS)], _piston
    )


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
        damping_eta=with_parallel_damping(
            spec, np.full(1, _AIR_DAMPING), np.asarray([frequency]),
            np.asarray([_UNIT_MASS]),
        ),
        port_maps=maps,
        radiation_resistance=np.asarray([resistance]),
        labels=("air_column",),
        material=None,
        total_mass_kg=RHO_AIR * area * length,
        aperture=_open_end_aperture(radius, frequency),
        faces=(disk_piston(radius),),
        modal_inertia=(mass_inertia(_UNIT_MASS),),
    )
