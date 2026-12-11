"""Fluid-junction port weights and coordinate-aware energy blocks."""
from __future__ import annotations

import numpy as np

from ...core.constants import C_AIR, RHO_AIR
from .spec import ElementSpec


def default_port_weight(port, element: ElementSpec) -> float:
    """Area weight for an area port, unity for a volume coordinate."""
    if port.kind == "volume":
        return 1.0
    if element.kind not in {"plate", "air_volume"}:
        raise ValueError(
            f"Port {element.id}.{port.id} needs an explicit area_m2"
        )
    return float(element.dims_m[0]*element.dims_m[1])


def port_weight(port, element: ElementSpec) -> float:
    """The physical area or volume weight carried by one fluid port."""
    if port.kind not in {"area", "volume"}:
        raise ValueError(
            f"Port {element.id}.{port.id} must be an area or volume port"
        )
    if port.kind == "volume":
        return 1.0
    if port.area_m2 is not None:
        return float(port.area_m2)
    return default_port_weight(port, element)


def _fluid_damping(junction, product, zero):
    if junction.damping_ns_m:
        return junction.damping_ns_m*product
    if junction.fluid_damping_pa_s_m3:
        return junction.fluid_damping_pa_s_m3*product
    return zero.copy()


def fluid_blocks(junction, size: int, direction: np.ndarray):
    """Compliance, inertance and damping in the declared coordinates."""
    zero = np.zeros((size, size))
    product = direction @ direction.T
    compliance = RHO_AIR*C_AIR**2/junction.volume_m3
    stiffness = compliance*product
    mass = (junction.inertance_kg_m4*product
            if junction.inertance_kg_m4 else zero.copy())
    damping = _fluid_damping(junction, product, zero)
    return mass, stiffness, damping
