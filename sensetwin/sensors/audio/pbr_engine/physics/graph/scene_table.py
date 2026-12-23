"""The table object: a top on four legs, with the frame's rigid-body motion.

A table is one object, not a support condition: its top carries the strike
surface and its legs carry the load into the floor. The top's plate basis
alone cannot heave or rock, so the scene enables the plate's rigid-body
coordinates; the four leg junctions then couple the frame to the bending
modes, and a body that rests on the table composes this object's modes.

The leg geometry is the workcell asset's: four corner posts measured at
27 by 27 mm and 737 mm tall, attached at 0.41 of each span from the centre,
in the aluminium the frame beside them is made of.
"""
from __future__ import annotations

from dataclasses import replace

from ...material.si.catalog import resolve_si_material
from ..faces import TABLE_RECEIVER
from ..sided_kernel import FREE
from .scenes import _leg_junctions, _table_profile
from .spec import AssemblySpec, ElementSpec, PortSpec

LEG_SECTION_M = 0.027
LEG_LENGTH_M = 0.737
LEG_MATERIAL = "aluminum"
LEG_OFFSET_RATIO = (0.41, 0.42)
LEG_DAMPING_RATIO = 0.02


def leg_points(dims_m) -> tuple[tuple[float, float, float], ...]:
    """The four leg attachment points of a table of these dims."""
    x = LEG_OFFSET_RATIO[0] * dims_m[0]
    y = LEG_OFFSET_RATIO[1] * dims_m[1]
    return tuple(
        (sx * x, sy * y, 0.0)
        for sx in (-1.0, 1.0)
        for sy in (-1.0, 1.0)
    )


def table_scene(material: str = "hardwood",
                dims_m: tuple[float, float, float] = (1.0, 0.65, 0.035),
                thickness_m: float | None = None,
                points: tuple[tuple[float, float, float], ...] = (
                    (0.0, 0.0, 0.0),
                ),
                rails: tuple[PortSpec, ...] = (),
                max_modes: int | None = None) -> AssemblySpec:
    """A tabletop with its three rigid-body coordinates on four legs.

    ``rails`` is empty for a plain bench. A rail fixture resting on the top
    states its two interior lines here, so the baseplate has a face to meet
    away from the plate's nodal rim.
    """
    mat = resolve_si_material(material)
    thickness = thickness_m or dims_m[2]
    body_mass = mat.density_kg_m3 * dims_m[0] * dims_m[1] * thickness
    # The legs are physical junctions, so every port carries the physical
    # modal coupling and the leg points see the mode shape they sit on.
    profile = replace(
        _table_profile(mat, dims_m, thickness, "table_resting", 1.0,
                       body_mass),
        flat_pickup=False, physical_ports=True,
    )
    leg_ports, junctions = _leg_junctions(
        leg_points(dims_m), LEG_MATERIAL, body_mass,
        (LEG_SECTION_M, LEG_SECTION_M, LEG_LENGTH_M), LEG_DAMPING_RATIO)
    strike_ports = tuple(
        PortSpec(f"p{index}", "point", position=point)
        for index, point in enumerate(points)
    )
    element = ElementSpec(
        "plate", "plate", material, dims_m, boundary="free",
        thickness_m=thickness, ports=strike_ports + leg_ports + rails,
        max_modes=max_modes, profile=profile,
        face_receiver=TABLE_RECEIVER, environment=FREE, rigid_body=True,
    )
    contact_ports = tuple(f"plate.{port.id}" for port in strike_ports)
    rail_ports = tuple(f"plate.{port.id}" for port in rails)
    return AssemblySpec((element,), junctions, contact_ports=contact_ports,
                        support_ports=contact_ports + rail_ports,
                        name="table")
