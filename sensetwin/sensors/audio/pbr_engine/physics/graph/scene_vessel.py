"""Open cylindrical vessel: wall, floor, air column and wall junction."""
from __future__ import annotations

import math

from ...core.constants import PI
from ...material.si.catalog import resolve_si_material
from ..modal.shell import shell_orders
from .spec import AssemblySpec, ElementSpec, JunctionSpec, PortSpec


def _positive(name: str, value: float) -> None:
    if value <= 0.0:
        raise ValueError(f"Vessel {name} must be positive")


def _floor_points(points):
    return tuple(
        PortSpec(f"p{index}", "point", position=point)
        for index, point in enumerate(points)
    )


def _mount_share(mat, radius, height, thickness):
    edge = math.sqrt(radius * thickness) / (
        3.0 * (1.0 - mat.poisson ** 2)
    ) ** 0.25
    return min(1.0, edge / height)


def _vessel_elements(mat, radius, height, thickness, floor_thickness,
                     floor_boundary, points, max_modes, mount_damping,
                     structural_scale):
    orders = tuple(map(int, shell_orders(
        radius, height, thickness, mat.poisson)))
    samples = 2 * (max(orders) + 1)
    share = _mount_share(mat, radius, height, thickness)
    damping = share * mount_damping
    area = PI * radius * radius
    wall = ElementSpec(
        "wall", "shell", mat.name, (radius, height, thickness),
        boundary="free", thickness_m=thickness,
        ports=(
            PortSpec("bottom", "ring", position=(0.0, 0.0, 0.0),
                     radius_m=radius, samples=samples),
            PortSpec("top", "ring", position=(0.0, 0.0, height),
                     radius_m=radius, samples=samples),
            PortSpec("side", "point",
                     position=(radius, 0.0, height / 2.0)),
        ),
        max_modes=max_modes, parallel_damping_ns_m=damping,
        structural_damping_scale=structural_scale,
    )
    floor = ElementSpec(
        "floor", "plate", mat.name, (radius, radius, floor_thickness),
        boundary=floor_boundary, thickness_m=floor_thickness,
        planform="circular",
        ports=(
            PortSpec("ring", "ring", position=(0.0, 0.0, 0.0),
                     radius_m=radius, samples=samples),
            PortSpec("area", "area", area_m2=area),
        ) + _floor_points(points),
        rim_orders=orders,
        parallel_damping_ns_m=damping,
        structural_damping_scale=structural_scale,
    )
    air = ElementSpec(
        "air", "air_column", mat.name,
        (height, 2.0 * radius, 2.0 * radius),
        ports=(PortSpec("volume", "volume"),),
    )
    wall_junction = ElementSpec(
        "wall_junction", "beam", mat.name,
        (height, 2.0 * PI * radius, thickness),
        boundary="clamped", beam_basis="axial",
        parallel_damping_ns_m=damping,
        structural_damping_scale=structural_scale,
        ports=(PortSpec("foot", "point",
                        position=(height / 2.0, 0.0, 0.0)),),
    )
    return wall, floor, air, wall_junction


def _vessel_junctions(coupling: float, points) -> tuple:
    junctions = [
        JunctionSpec("floor_wall", "glue",
                     ("floor.ring", "wall.bottom")),
        JunctionSpec("floor_air", "glue",
                     ("floor.area", "air.volume")),
    ]
    if coupling > 0.0 and points:
        junctions.append(
            JunctionSpec("wall_foot", "spring",
                         ("floor.p0", "wall_junction.foot"),
                         stiffness_n_m=coupling)
        )
    return tuple(junctions)


def vessel_scene(material: str = "hardwood",
                 radius_m: float = 0.08,
                 height_m: float = 0.12,
                 thickness_m: float = 0.003,
                 floor_thickness_m: float | None = None,
                 floor_boundary: str = "simply_supported",
                 points: tuple[tuple[float, float, float], ...] = (
                     (0.0, 0.0, 0.0),
                 ),
                 wall_junction_coupling_n_m: float = 1.0e3,
                 mount_damping_ns_m: float = 0.0,
                 structural_damping_scale: float = 1.0,
                 max_modes: int | None = None) -> AssemblySpec:
    """An open cylinder with a floor, open air column and wall junction.

    The floor is glued to the wall at the bottom rim. The air column's
    volume coordinate is glued to the floor's area mean, so the floor and
    the open pipe exchange volume velocity. The wall-junction family is an
    equivalent axial beam with the wall's mass and quarter-wave length.

    The air element is an open-pipe ``air_column``: a one-end-closed
    quarter-wave mode with an end correction. It is not a cavity cross
    section; a cavity remains an ``air_volume`` with an equivalent area and
    height.

    ``points`` are floor contact points in the floor's local (x, y)
    coordinates. The wall, floor, air and wall-junction member are
    permanently joined; this is one object, not an assembly of detachable
    parts. The wall-junction spring is a weak scene calibration, not a
    second object.
    """
    _positive("radius_m", radius_m)
    _positive("height_m", height_m)
    _positive("thickness_m", thickness_m)
    floor_thickness = floor_thickness_m or thickness_m
    _positive("floor_thickness_m", floor_thickness)
    if wall_junction_coupling_n_m < 0.0:
        raise ValueError("Vessel wall-junction coupling must be non-negative")
    if mount_damping_ns_m < 0.0:
        raise ValueError("Vessel mount damping must be non-negative")
    mat = resolve_si_material(material)
    elements = _vessel_elements(
        mat, radius_m, height_m, thickness_m, floor_thickness,
        floor_boundary, points, max_modes, mount_damping_ns_m,
        structural_damping_scale,
    )
    junctions = _vessel_junctions(wall_junction_coupling_n_m, points)
    contact_ports = tuple(
        f"floor.p{index}" for index in range(len(points))
    )
    # The floor's rim is what the vessel stands on, and the wall's lip is
    # what a nested object can rest against. Strike points are not supports.
    support_ports = ("floor.ring", "wall.top")
    return AssemblySpec(
        elements, junctions, contact_ports=contact_ports,
        support_ports=support_ports,
        name="open_vessel",
    )
