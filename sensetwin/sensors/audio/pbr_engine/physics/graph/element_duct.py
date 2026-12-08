"""One-dimensional air plug: the neck or soundhole inertance."""
from __future__ import annotations

import math

import numpy as np

from ...core.constants import PI, RHO_AIR
from .model import ComponentModel
from .spec import ElementSpec

_END_CORRECTION = 1.7
_DUCT_DAMPING = 0.05


def build_duct(spec: ElementSpec) -> ComponentModel:
    """Compile an open air plug into one volume-displacement coordinate."""
    length, width, height = spec.dims_m
    area = width * height
    end = _END_CORRECTION * math.sqrt(area / PI)
    inertance = RHO_AIR * (length + end) / area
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
        total_mass_kg=RHO_AIR * area * length,
    )
