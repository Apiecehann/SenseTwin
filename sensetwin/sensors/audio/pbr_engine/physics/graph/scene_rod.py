"""Rod scenes: a wire rack and a solid cylinder."""
from __future__ import annotations

from .spec import AssemblySpec, ElementSpec, PortSpec


def _point_ports(points):
    return tuple(
        PortSpec(f"p{index}", "point", position=point)
        for index, point in enumerate(points)
    )


def wire_rack_scene(material: str = "steel",
                    length_m: float = 0.25,
                    diameter_m: float = 0.002,
                    points: tuple[tuple[float, float, float], ...] = (
                        (0.0, 0.0, 0.0),
                    ),
                    max_modes: int | None = None) -> AssemblySpec:
    """One fixed-end wire of a rack as a thin rod."""
    ports = _point_ports(points)
    element = ElementSpec(
        "wire", "rod", material,
        (length_m, diameter_m, diameter_m),
        boundary="clamped", ports=ports, max_modes=max_modes,
    )
    contact_ports = tuple(
        f"wire.p{index}" for index in range(len(points))
    )
    return AssemblySpec(
        (element,), (), contact_ports=contact_ports,
        support_ports=contact_ports, name="wire_rack",
    )


def solid_cylinder_scene(material: str = "hardwood",
                         radius_m: float = 0.02,
                         length_m: float = 0.15,
                         points: tuple[tuple[float, float, float], ...] = (
                             (0.0, 0.0, 0.0),
                         ),
                         max_modes: int | None = None) -> AssemblySpec:
    """An upright cylinder in the legacy rod approximation."""
    ports = _point_ports(points)
    diameter = 2.0 * radius_m
    element = ElementSpec(
        "cylinder", "rod", material,
        (length_m, diameter, diameter),
        boundary="free", ports=ports, max_modes=max_modes,
    )
    contact_ports = tuple(
        f"cylinder.p{index}" for index in range(len(points))
    )
    return AssemblySpec(
        (element,), (), contact_ports=contact_ports,
        support_ports=contact_ports,
        name="solid_cylinder",
    )
