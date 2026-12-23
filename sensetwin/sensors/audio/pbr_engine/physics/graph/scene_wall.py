"""Wall scene: one upright panel clamped along its foot."""
from __future__ import annotations

from ...material.si.catalog import resolve_si_material
from ..modal.plate import _plate_scale
from .spec import AssemblySpec, ElementSpec, PortSpec


def _support_bending(material: str, thickness_m: float | None,
                     areal_mass_kg_m2: float | None) -> tuple:
    """The table's bending stiffness per unit width and areal mass.

    A clamped foot pumps its table by rotation; the scene states the table
    the wall stands on as the two scalars that line impedance needs.
    """
    if not material or thickness_m is None or areal_mass_kg_m2 is None:
        return None, None
    bench = resolve_si_material(material)
    scale = _plate_scale(bench, thickness_m)
    return bench.density_kg_m3 * thickness_m * scale ** 2, areal_mass_kg_m2


def wall_scene(material: str = "hardwood",
               width_m: float = 0.60,
               height_m: float = 0.40,
               thickness_m: float = 0.02,
               points: tuple[tuple[float, float, float], ...] = (
                   (0.0, 0.0, 0.0),
               ),
               max_modes: int | None = None,
               support_material: str = "",
               support_thickness_m: float | None = None,
               support_areal_mass_kg_m2: float | None = None) -> AssemblySpec:
    """A clamped-free panel struck on its face.

    A wall that stands on a table states that table: the foot's rotational
    line impedance absorbs power into it, and the table's bending stiffness
    and areal mass are what the transmission reads.
    """
    ports = tuple(
        PortSpec(f"p{index}", "point", position=point)
        for index, point in enumerate(points)
    )
    bending, areal = _support_bending(
        support_material, support_thickness_m, support_areal_mass_kg_m2)
    element = ElementSpec(
        "wall", "wall", material,
        (width_m, height_m, thickness_m),
        boundary="clamped", thickness_m=thickness_m,
        ports=ports, max_modes=max_modes,
        support_bending_n_m=bending, support_areal_mass_kg_m2=areal,
    )
    contact_ports = tuple(
        f"wall.p{index}" for index in range(len(points))
    )
    return AssemblySpec(
        (element,), (), contact_ports=contact_ports,
        support_ports=contact_ports, name="fixed_wall",
    )
