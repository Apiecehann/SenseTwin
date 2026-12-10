"""Wall scene: one upright panel clamped along its foot."""
from __future__ import annotations

from .spec import AssemblySpec, ElementSpec, PortSpec


def wall_scene(material: str = "hardwood",
               width_m: float = 0.60,
               height_m: float = 0.40,
               thickness_m: float = 0.02,
               points: tuple[tuple[float, float, float], ...] = (
                   (0.0, 0.0, 0.0),
               ),
               max_modes: int = 12) -> AssemblySpec:
    """A clamped-free panel struck on its face."""
    ports = tuple(
        PortSpec(f"p{index}", "point", position=point)
        for index, point in enumerate(points)
    )
    element = ElementSpec(
        "wall", "wall", material,
        (width_m, height_m, thickness_m),
        boundary="clamped", thickness_m=thickness_m,
        ports=ports, max_modes=max_modes,
    )
    contact_ports = tuple(
        f"wall.p{index}" for index in range(len(points))
    )
    return AssemblySpec(
        (element,), (), contact_ports=contact_ports,
        support_ports=contact_ports, name="fixed_wall",
    )
