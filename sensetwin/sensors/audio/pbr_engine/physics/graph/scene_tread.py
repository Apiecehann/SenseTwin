"""Stair tread scene: one thick plate with bending and surface waves."""
from __future__ import annotations

from .spec import AssemblySpec, ElementSpec, PortSpec


def stair_tread_scene(material: str = "hardwood",
                      length_m: float = 0.30,
                      width_m: float = 0.25,
                      thickness_m: float = 0.04,
                      boundary: str = "clamped",
                      points: tuple[tuple[float, float, float], ...] = (
                          (0.0, 0.0, 0.0),
                      ),
                      max_modes: int | None = None) -> AssemblySpec:
    """A thick stock tread held between its ends."""
    ports = tuple(
        PortSpec(f"p{index}", "point", position=point)
        for index, point in enumerate(points)
    )
    element = ElementSpec(
        "tread", "thick_plate", material,
        (length_m, width_m, thickness_m),
        boundary=boundary, thickness_m=thickness_m,
        ports=ports, max_modes=max_modes,
    )
    contact_ports = tuple(
        f"tread.p{index}" for index in range(len(points))
    )
    return AssemblySpec(
        (element,), (), contact_ports=contact_ports,
        support_ports=contact_ports, name="stair_tread",
    )
