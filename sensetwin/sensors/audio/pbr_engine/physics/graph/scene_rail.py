"""Rail family scenes: the free slab, its steel baseplate and the bench.

A rail-supported plate is three objects, not one: a free slab carried by two
interior line bearings, the steel baseplate those bearings sit on, and the
bench the fixture stands on. Each is a scene of its own; the group layer
(`physics/group/rail.py`) binds them with two-ended line springs, so the bank
is one assembly while the objects stay separate.

Section and length are the legacy rail family's own: the line stiffness is
the Hertz line stiffness of the slab on a rail of the stated radius, the
baseplate is the fixture's measured footprint and gauge, and the line length
is the slab width. No scene here states a tuning constant.
"""
from __future__ import annotations

import math

from ...core.constants import PI, STANDARD_GRAVITY
from ...material.si.catalog import resolve_si_material
from ..modal.plate import _wood_axes
from .scene_table import table_scene
from .spec import AssemblySpec, ElementSpec, JunctionSpec, PortSpec

_SIDES = (("left", -1.0), ("right", 1.0))


def _rim_lines(length: float, width: float) -> tuple[PortSpec, ...]:
    """Four sampled rim lines for the slab's free-edge coordinates."""
    return (
        PortSpec("rim_left", "line", (-length / 2.0, 0.0, 0.0),
                 direction=(0.0, 1.0, 0.0), length_m=width),
        PortSpec("rim_right", "line", (length / 2.0, 0.0, 0.0),
                 direction=(0.0, 1.0, 0.0), length_m=width),
        PortSpec("rim_bottom", "line", (0.0, -width / 2.0, 0.0),
                 direction=(1.0, 0.0, 0.0), length_m=length),
        PortSpec("rim_top", "line", (0.0, width / 2.0, 0.0),
                 direction=(1.0, 0.0, 0.0), length_m=length),
    )


def _free_edge_junctions(rims: tuple[PortSpec, ...]):
    """Name each rim line without constraining or loading its motion."""
    return tuple(
        JunctionSpec(f"free_{port.id}", "glue",
                     (f"plate.{port.id}", f"plate.{port.id}"))
        for port in rims
    )


def _validate(rail_radius: float, rail_spacing: float | None) -> None:
    if rail_radius <= 0.0:
        raise ValueError("Rail radius must be positive")
    if rail_spacing is not None and rail_spacing <= 0.0:
        raise ValueError("Rail spacing must be positive")


def _span(rail_spacing_m: float | None, length: float) -> float:
    span = rail_spacing_m or length
    return 0.99 * length if span >= length else span


def _line_stiffness(mat, width: float, thickness: float, rail_radius: float,
                    preload_n: float) -> float:
    """The Hertz stiffness density of a rail of this radius.

    The half-width is the line contact's own: the pre-load spread over the
    rail length by the radial modulus. The compliance then integrates the
    plane-strain response from that half-width to the far face. The formula
    gives the whole line's N/m stiffness; ports state its N/m² density.
    """
    if preload_n <= 0.0:
        raise ValueError("A rail line needs a positive pre-load")
    axes, _ = _wood_axes(mat)
    radial = mat.youngs_pa * axes[1] / (1.0 - mat.poisson ** 2 * axes[1])
    half_width = math.sqrt(
        4.0 * preload_n * rail_radius / (PI * radial * width)
    )
    total = PI * width * radial / (2.0 * math.log1p(
        4.0 * thickness / half_width
    ))
    return total / width


def _line(port_id: str, sign: float, span: float, length: float,
          radius: float | None, stiffness: float | None = None,
          offset: tuple[float, float] = (0.0, 0.0)) -> PortSpec:
    """One rail line across the width, at its side of the span."""
    return PortSpec(
        port_id, "line",
        position=(offset[0] + sign * span / 2.0, offset[1], 0.0),
        direction=(0.0, 1.0, 0.0), length_m=length, radius_m=radius,
        line_stiffness_n_m2=stiffness,
    )


def _rail_lines(prefix: str, span: float, length: float,
                radius: float | None, stiffness: float | None = None,
                offset: tuple[float, float] = (0.0, 0.0),
                ) -> tuple[PortSpec, ...]:
    return tuple(
        _line(f"{prefix}_{side}", sign, span, length, radius, stiffness,
              offset)
        for side, sign in _SIDES
    )


def rail_scene(material: str = "hardwood",
               dims_m: tuple[float, float, float] = (
                   0.40, 0.30, 0.004),
               thickness_m: float | None = None,
               rail_spacing_m: float | None = None,
               rail_radius_m: float = 0.005,
               points: tuple[tuple[float, float, float], ...] = (
                   (0.0, 0.0, 0.0),
               ),
               max_modes: int = 12) -> AssemblySpec:
    """The free slab: two bearings, four named rims and its strike points.

    The bearings are inside the plate, where its nodal basis carries motion.
    Self-glues name the rim lines so the compiler adds their condensed free-
    edge coordinates without adding a support. The stiffness a bearing states
    is the legacy value at half the slab's weight; the baseplate is what the
    bearing is bound to, not part of this object.
    """
    _validate(rail_radius_m, rail_spacing_m)
    mat = resolve_si_material(material)
    thickness = thickness_m or dims_m[2]
    length, width, _ = dims_m
    mass = mat.density_kg_m3 * length * width * thickness
    span = _span(rail_spacing_m, length)
    stiffness = _line_stiffness(
        mat, width, thickness, rail_radius_m,
        mass * STANDARD_GRAVITY / 2.0,
    )
    strike_ports = tuple(
        PortSpec(f"p{index}", "point", position=point)
        for index, point in enumerate(points)
    )
    rails = _rail_lines("rail", span, width, rail_radius_m, stiffness)
    rims = _rim_lines(length, width)
    plate = ElementSpec(
        "plate", "plate", mat.name, dims_m, boundary="free",
        thickness_m=thickness, ports=strike_ports + rails + rims,
        max_modes=max_modes, rigid_body=True,
    )
    contact_ports = tuple(f"plate.p{index}" for index in range(len(points)))
    return AssemblySpec(
        (plate,), _free_edge_junctions(rims), contact_ports=contact_ports,
        support_ports=contact_ports + tuple(
            f"plate.{port.id}" for port in rails),
        name="rail_supported",
    )


def _check_fits(footprint, span: float, width: float) -> None:
    lx, ly = footprint
    if span >= lx or width > ly:
        raise ValueError(
            "The rail lines lie outside the baseplate footprint"
        )


def baseplate_scene(footprint_m: tuple[float, float] = (0.30, 0.23),
                    gauge_m: float = 0.008,
                    span_m: float = 0.17,
                    width_m: float = 0.16,
                    *, preload_n: float,
                    rail_radius_m: float = 0.005,
                    material: str = "steel",
                    max_modes: int = 12) -> AssemblySpec:
    """The steel baseplate the rail lines sit on, and the bench beneath it.

    Its top lines meet the slab; its foot lines meet the bench. The foot
    lines state the same legacy bearing stiffness at the resting load, so the
    two couplings are the same physical line, one on each face. The lines
    sample the plate away from its rim, where the plate basis carries motion.
    """
    _check_fits(footprint_m, span_m, width_m)
    lx, ly = footprint_m
    mat = resolve_si_material(material)
    stiffness = _line_stiffness(
        mat, width_m, gauge_m, rail_radius_m, preload_n)
    top = _rail_lines("top", span_m, width_m, None)
    foot = _rail_lines("foot", span_m, width_m, rail_radius_m, stiffness)
    plate = ElementSpec(
        "plate", "plate", mat.name, (lx, ly, gauge_m), boundary="free",
        thickness_m=gauge_m, ports=top + foot, max_modes=max_modes,
    )
    return AssemblySpec(
        (plate,), (), support_ports=tuple(
            f"plate.{port.id}" for port in top + foot),
        name="rail_baseplate",
    )


def rail_bench_scene(table_material: str = "hardwood",
                     dims_m: tuple[float, float, float] = (
                         1.2, 0.8, 0.05),
                     span_m: float = 0.17,
                     width_m: float = 0.16,
                     offset_m: tuple[float, float] = (0.0, 0.0),
                     max_modes: int = 12) -> AssemblySpec:
    """The bench: the table object with the fixture's two rail lines on top."""
    rails = _rail_lines("rail", span_m, width_m, None, offset=offset_m)
    return table_scene(
        material=table_material, dims_m=dims_m,
        thickness_m=dims_m[2], rails=rails, max_modes=max_modes,
    )
