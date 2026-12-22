"""Fluid-junction port weights and coordinate-aware energy blocks."""
from __future__ import annotations

import numpy as np

from .numeric import combine, energy
from .spec import ElementSpec


def default_port_weight(port, element: ElementSpec) -> float:
    """Area weight for an area port, unity for a volume coordinate."""
    if port.kind == "volume":
        return 1.0
    if element.kind not in {"plate", "air_volume"}:
        raise ValueError(
            f"Port {element.id}.{port.id} needs an explicit area_m2"
        )
    x, y = element.dims_m[:2]
    return combine(np.ones(1), weights=[(x, y)]).item()


def port_weight(port, element: ElementSpec) -> float:
    """The physical area or volume weight carried by one fluid port."""
    if port.kind not in {"area", "volume"}:
        raise ValueError(
            f"Port {element.id}.{port.id} must be an area or volume port"
        )
    if port.kind == "volume":
        return 1.0
    return _area(port, element)


def _area(port, element):
    if port.area_m2 is not None:
        return float(port.area_m2)
    return default_port_weight(port, element)


def fluid_blocks(junction, size: int, direction: np.ndarray):
    """Compliance, inertance and damping in the declared coordinates."""
    damping = junction.damping_ns_m or junction.fluid_damping_pa_s_m3
    return energy(direction, 0, damping, mass=junction.inertance_kg_m4,
                  volume=junction.volume_m3)
