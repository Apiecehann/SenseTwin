"""One-dimensional air plug: the neck or soundhole inertance."""
from __future__ import annotations

import math

import numpy as np

import sensetwin.sensors.audio.pbr_engine.physics.graph.element_numeric as en

from ...core.constants import RHO_AIR
from ..radiation import SurfaceAperture, tube_mouths
from .inertia import volume_inertia
from .model import ComponentModel
from .spec import ElementSpec

_END_CORRECTION = 1.7
_DUCT_DAMPING = 0.05
# A lumped plug has no mode of its own; this only fixes a single-element read.
_LUMPED_REFERENCE_HZ = 100.0


def _piston(index: int, points: np.ndarray) -> np.ndarray:
    return np.ones(len(points), dtype=float)


def _mouths(spec: ElementSpec) -> tuple[float, float]:
    values = tuple(float(value) for value in spec.duct_mouths)
    if len(values) != 2 or not all(math.isfinite(v) for v in values):
        raise ValueError(f"duct {spec.id!r} needs two finite mouths")
    if values[0] == 0.0 and values[1] == 0.0:
        raise ValueError(f"duct {spec.id!r} needs a radiating mouth")
    return values


def _aperture(spec: ElementSpec, length: float, width: float,
              height: float) -> SurfaceAperture:
    """Project the mouths onto the free field.

    The plug's coordinate already carries its physical inertance as the modal
    mass, so the aperture is the pressure per unit coordinate velocity: the
    weights are normalized by area and the row mass is one.
    """
    points, weights = tube_mouths(
        length, width, height, _LUMPED_REFERENCE_HZ, _mouths(spec)
    )
    return SurfaceAperture(
        points, weights, [(_LUMPED_REFERENCE_HZ, 1.0)], _piston,
        receiver=(0.5 * length + 1.0, 0.0, 0.0),
    )


def build_duct(spec: ElementSpec) -> ComponentModel:
    """Compile an open air plug into one volume-displacement coordinate."""
    length, width, height = spec.dims_m
    params = [length, width, height, RHO_AIR, _END_CORRECTION]
    inertance, mass = en.run(839, params, 2, [])
    maps = {port.id: np.asarray([[1.0]]) for port in spec.ports}
    return ComponentModel(
        element_id=spec.id,
        kind="duct",
        M=np.asarray([[inertance]]),
        K=np.zeros((1, 1)),
        damping_eta=np.asarray([_DUCT_DAMPING]),
        port_maps=maps,
        radiation_resistance=np.zeros(1),
        labels=("air_plug",),
        material=None,
        total_mass_kg=mass,
        aperture=_aperture(spec, length, width, height),
        modal_inertia=(volume_inertia(inertance),),
    )
