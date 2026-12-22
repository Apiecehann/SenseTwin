"""Open air column: the quarter-wave mode of a pipe closed at one end."""
from __future__ import annotations

import numpy as np

import sensetwin.sensors.audio.pbr_engine.physics.graph.element_numeric as en

from ...core.constants import AIR_IMPEDANCE, C_AIR, RHO_AIR
from ..faces import disk_piston
from ..radiation import CircularPlateAperture
from .inertia import mass_inertia
from .model import ComponentModel
from .parallel_damping import with_parallel_damping
from .spec import ElementSpec

_AIR_DAMPING = 0.002
_UNIT_MASS = 1.0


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
    params = [length, diameter, C_AIR, AIR_IMPEDANCE, RHO_AIR]
    radius, frequency, resistance, mass = en.run(838, params, 4, [])
    maps = {port.id: np.ones((1, 1)) for port in spec.ports}
    return ComponentModel(
        element_id=spec.id,
        kind="air_column",
        M=np.eye(1),
        K=en.stiffness([frequency]),
        damping_eta=with_parallel_damping(
            spec, np.full(1, _AIR_DAMPING), np.asarray([frequency]),
            np.asarray([_UNIT_MASS]),
        ),
        port_maps=maps,
        radiation_resistance=np.asarray([resistance]),
        labels=("air_column",),
        material=None,
        total_mass_kg=mass,
        aperture=_open_end_aperture(radius, frequency),
        faces=(disk_piston(radius),),
        modal_inertia=(mass_inertia(_UNIT_MASS),),
    )
