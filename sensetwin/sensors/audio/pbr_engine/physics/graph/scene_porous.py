"""Porous pad scene: a fibrous layer resting on a rigid backing."""
from __future__ import annotations

from .spec import AssemblySpec, ElementSpec, PortSpec


def porous_pad_scene(material: str = "open_cell_foam",
                     dims_m: tuple[float, float, float] = (
                         0.20, 0.20, 0.02),
                     points: tuple[tuple[float, float, float], ...] = (
                         (0.0, 0.0, 0.0),
                     ),
                     max_modes: int = 4) -> AssemblySpec:
    """A drained-frame pad whose base rests on a rigid substrate."""
    ports = tuple(
        PortSpec(f"p{index}", "point", position=point)
        for index, point in enumerate(points)
    )
    element = ElementSpec(
        "pad", "porous", material, dims_m,
        boundary="rigid", ports=ports, max_modes=max_modes,
    )
    contact_ports = tuple(
        f"pad.p{index}" for index in range(len(points))
    )
    return AssemblySpec(
        (element,), (), contact_ports=contact_ports, name="porous_pad"
    )
