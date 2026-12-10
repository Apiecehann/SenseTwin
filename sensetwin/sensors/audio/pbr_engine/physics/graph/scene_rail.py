"""Rail-supported plate: two distributed line bearings on a free plate."""
from __future__ import annotations

import math

from ...core.constants import PI
from ...material.si.catalog import resolve_si_material
from ..modal.plate import _wood_axes
from .spec import AssemblySpec, ElementSpec, JunctionSpec, PortSpec


def _validate(rail_radius: float, damping: float) -> None:
    if rail_radius <= 0.0:
        raise ValueError("Rail radius must be positive")
    if damping < 0.0:
        raise ValueError("Rail line damping must be non-negative")


def _span(rail_spacing_m: float | None, length: float) -> float:
    span = rail_spacing_m or length
    return 0.99 * length if span >= length else span


def _line_stiffness(mat, dims, thickness: float, rail_radius: float,
                    mass: float) -> float:
    length, width, _ = dims
    axes, _ = _wood_axes(mat)
    radial = mat.youngs_pa * axes[1] / (1.0 - mat.poisson ** 2 * axes[1])
    preload = mass * 9.81 / 2.0
    half_width = math.sqrt(
        4.0 * preload * rail_radius / (PI * radial * width)
    )
    return PI * width * radial / (2.0 * math.log1p(
        4.0 * thickness / half_width
    ))


def rail_scene(material: str = "hardwood",
               dims_m: tuple[float, float, float] = (
                   0.40, 0.30, 0.004),
               thickness_m: float | None = None,
               rail_spacing_m: float | None = None,
               rail_radius_m: float = 0.005,
               line_damping_ns_m2: float = 0.0,
               points: tuple[tuple[float, float, float], ...] = (
                   (0.0, 0.0, 0.0),
               ),
               max_modes: int = 12) -> AssemblySpec:
    """A free plate carried by two finite-width rail lines.

    Each rail is a ``line`` port along the plate width and a
    ``line_support`` whose stiffness is the legacy Hertz line stiffness.
    The supports are elastic foundations, so the plate settles instead of
    being grounded. The baseplate and the bench are separate objects and
    are not part of this assembly.
    """
    _validate(rail_radius_m, line_damping_ns_m2)
    mat = resolve_si_material(material)
    thickness = thickness_m or dims_m[2]
    length, width, _ = dims_m
    mass = mat.density_kg_m3 * length * width * thickness
    span = _span(rail_spacing_m, length)
    stiffness = _line_stiffness(
        mat, dims_m, thickness, rail_radius_m, mass
    )
    ports = tuple(
        PortSpec(f"p{index}", "point", position=point)
        for index, point in enumerate(points)
    )
    rail_ports = tuple(
        PortSpec(
            f"rail_{side}", "line", position=(sign * span / 2.0, 0.0, 0.0),
            direction=(0.0, 1.0, 0.0), length_m=width,
        )
        for side, sign in (("left", -1.0), ("right", 1.0))
    )
    plate = ElementSpec(
        "plate", "plate", mat.name, dims_m, boundary="free",
        thickness_m=thickness, ports=ports + rail_ports,
        max_modes=max_modes,
    )
    junctions = tuple(
        JunctionSpec(
            f"bearing_{side}", "line_support", (f"plate.rail_{side}",),
            line_stiffness_n_m2=stiffness,
            line_damping_ns_m2=line_damping_ns_m2 or None,
        )
        for side in ("left", "right")
    )
    contact_ports = tuple(
        f"plate.p{index}" for index in range(len(points))
    )
    return AssemblySpec(
        (plate,), junctions, contact_ports=contact_ports,
        support_ports=contact_ports + tuple(
            f"plate.rail_{side}" for side in ("left", "right")
        ),
        name="rail_supported",
    )
