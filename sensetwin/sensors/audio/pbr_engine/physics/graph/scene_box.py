"""Graph-native closed box: six supported panels and one lumped cavity."""
from __future__ import annotations

from ...core.constants import RHO_AIR
from ...material.si.catalog import resolve_si_material
from .spec import AssemblySpec, ElementSpec, JunctionSpec, PortSpec


def _inner_dims(dims, thickness: float):
    inner = tuple(length - 2.0 * thickness for length in dims)
    if any(length <= 0.0 for length in inner):
        raise ValueError("Box walls leave no inner cavity")
    return inner


def _cavity_inertance(volume: float, inner) -> float:
    # The first cavity mode runs along the shortest inner dimension.
    area = volume / min(inner)
    return RHO_AIR * volume / (3.0 * area * area)


def _panel(element_id: str, material: str, dims, thickness: float,
           area: float, max_modes: int,
           points=()) -> ElementSpec:
    ports = [PortSpec("area", "area", area_m2=area)]
    ports.extend(
        PortSpec(f"p{index}", "point", position=point)
        for index, point in enumerate(points)
    )
    return ElementSpec(
        element_id, "plate", material, dims,
        boundary="simply_supported", thickness_m=thickness,
        ports=tuple(ports), max_modes=max_modes,
    )


def _panels(material: str, dims, thickness: float, points,
            max_modes: int):
    x, y, z = dims
    return (
        _panel("top", material, (x, y, thickness), thickness,
               x * y, max_modes, points),
        _panel("bottom", material, (x, y, thickness), thickness,
               x * y, max_modes),
        _panel("left", material, (y, z, thickness), thickness,
               y * z, max_modes),
        _panel("right", material, (y, z, thickness), thickness,
               y * z, max_modes),
        _panel("front", material, (x, z, thickness), thickness,
               x * z, max_modes),
        _panel("back", material, (x, z, thickness), thickness,
               x * z, max_modes),
    )


def box_scene(material: str = "hardwood",
              dims_m: tuple[float, float, float] = (0.30, 0.20, 0.15),
              thickness_m: float = 0.004,
              points: tuple[tuple[float, float, float], ...] = (
                  (0.0, 0.0, 0.0),
              ),
              max_modes: int = 6,
              cavity_damping_ns_m: float = 0.0) -> AssemblySpec:
    """A sealed rectangular box: six simply supported panels, one cavity.

    The panel edges are held by the rigid frame implied by the simply
    supported plate basis. The cavity is a lumped compliance and inertance
    between the signed panel area motions; it models the lowest cavity mode,
    not higher axial or three-dimensional cavity modes.

    ``points`` are top-panel contact points in the panel's local (x, y)
    coordinates. A part that can detach is a different object and therefore
    a different assembly; this template describes only permanently joined
    panels.
    """
    mat = resolve_si_material(material)
    inner = _inner_dims(dims_m, thickness_m)
    volume = inner[0] * inner[1] * inner[2]
    panels = _panels(mat.name, dims_m, thickness_m, points, max_modes)
    ports = tuple(f"{element.id}.area" for element in panels)
    junction = JunctionSpec(
        "cavity", "fluid", ports, volume_m3=volume,
        damping_ns_m=cavity_damping_ns_m,
        inertance_kg_m4=_cavity_inertance(volume, inner),
    )
    contact_ports = tuple(
        f"top.p{index}" for index in range(len(points))
    )
    return AssemblySpec(
        panels, (junction,), contact_ports=contact_ports, name="closed_box"
    )
