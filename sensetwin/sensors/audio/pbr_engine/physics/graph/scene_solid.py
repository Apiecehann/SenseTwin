"""Solid scenes: a rectangular block and a sphere."""
from __future__ import annotations

from .spec import AssemblySpec, ElementSpec, PortSpec


def _point_ports(points):
    return tuple(
        PortSpec(f"p{index}", "point", position=point)
        for index, point in enumerate(points)
    )


def solid_block_scene(material: str = "hardwood",
                      dims_m: tuple[float, float, float] = (
                          0.30, 0.20, 0.15),
                      points: tuple[tuple[float, float, float], ...] = (
                          (0.0, 0.0, 0.0),
                      ),
                      max_modes: int = 42) -> AssemblySpec:
    """A rectangular solid block driven at one or more face points."""
    ports = _point_ports(points)
    element = ElementSpec(
        "block", "solid", material, dims_m, boundary="free",
        ports=ports, max_modes=max_modes, solid_basis="block",
    )
    contact_ports = tuple(
        f"block.p{index}" for index in range(len(points))
    )
    return AssemblySpec(
        (element,), (), contact_ports=contact_ports,
        support_ports=contact_ports, name="solid_block",
    )


def solid_sphere_scene(material: str = "hardwood",
                       radius_m: float = 0.08,
                       points: tuple[tuple[float, float, float], ...] = (
                           (0.0, 0.0, 0.0),
                       ),
                       max_modes: int = 4) -> AssemblySpec:
    """A solid sphere as one spheroidal family."""
    ports = _point_ports(points)
    element = ElementSpec(
        "sphere", "solid", material,
        (radius_m, radius_m, radius_m), boundary="free",
        ports=ports, max_modes=max_modes, solid_basis="sphere",
    )
    contact_ports = tuple(
        f"sphere.p{index}" for index in range(len(points))
    )
    return AssemblySpec(
        (element,), (), contact_ports=contact_ports,
        support_ports=contact_ports,
        name="solid_sphere",
    )
