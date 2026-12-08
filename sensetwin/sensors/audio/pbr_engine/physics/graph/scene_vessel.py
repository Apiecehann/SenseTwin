"""Open cylindrical vessel: shell wall, circular floor and air column."""
from __future__ import annotations

from ...core.constants import PI
from ...material.si.catalog import resolve_si_material
from .spec import AssemblySpec, ElementSpec, JunctionSpec, PortSpec


def _positive(name: str, value: float) -> None:
    if value <= 0.0:
        raise ValueError(f"Vessel {name} must be positive")


def _floor_points(points):
    return tuple(
        PortSpec(f"p{index}", "point", position=point)
        for index, point in enumerate(points)
    )


def vessel_scene(material: str = "hardwood",
                 radius_m: float = 0.08,
                 height_m: float = 0.12,
                 thickness_m: float = 0.003,
                 floor_thickness_m: float | None = None,
                 floor_boundary: str = "simply_supported",
                 points: tuple[tuple[float, float, float], ...] = (
                     (0.0, 0.0, 0.0),
                 ),
                 max_modes: int = 6) -> AssemblySpec:
    """An open cylinder with a circular floor and a coupled air column.

    The floor is glued to the wall at the bottom rim. The air column's
    piston coordinate is glued to the floor's area mean, so the floor and
    the cavity exchange volume velocity. The top is open; the air column's
    first axial mode is retained as an independent cavity coordinate.

    ``points`` are floor contact points in the floor's local (x, y)
    coordinates. The wall, floor and air are permanently joined; this is
    one object, not an assembly of detachable parts.
    """
    _positive("radius_m", radius_m)
    _positive("height_m", height_m)
    _positive("thickness_m", thickness_m)
    floor_thickness = floor_thickness_m or thickness_m
    _positive("floor_thickness_m", floor_thickness)
    mat = resolve_si_material(material)
    area = PI * radius_m * radius_m
    wall = ElementSpec(
        "wall", "shell", mat.name, (radius_m, height_m, thickness_m),
        boundary="free", thickness_m=thickness_m,
        ports=(
            PortSpec("bottom", "ring", position=(0.0, 0.0, 0.0),
                     radius_m=radius_m),
            PortSpec("top", "ring", position=(0.0, 0.0, height_m),
                     radius_m=radius_m),
            PortSpec("side", "point",
                     position=(radius_m, 0.0, height_m / 2.0)),
        ),
        max_modes=max_modes,
    )
    floor = ElementSpec(
        "floor", "circular_plate", mat.name,
        (radius_m, radius_m, floor_thickness),
        boundary=floor_boundary, thickness_m=floor_thickness,
        ports=(
            PortSpec("ring", "ring", position=(0.0, 0.0, 0.0),
                     radius_m=radius_m),
            PortSpec("area", "area", area_m2=area),
        ) + _floor_points(points),
        max_modes=2,
    )
    air = ElementSpec(
        "air", "air_column", mat.name, (radius_m, height_m, radius_m),
        ports=(PortSpec("volume", "volume"),), max_modes=2,
    )
    junctions = (
        JunctionSpec("floor_wall", "glue",
                     ("floor.ring", "wall.bottom")),
        JunctionSpec("floor_air", "glue",
                     ("floor.area", "air.volume")),
    )
    contact_ports = tuple(
        f"floor.p{index}" for index in range(len(points))
    )
    return AssemblySpec(
        (wall, floor, air), junctions, contact_ports=contact_ports,
        name="open_vessel",
    )
