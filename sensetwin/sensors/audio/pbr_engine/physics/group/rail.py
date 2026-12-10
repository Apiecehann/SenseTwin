"""The rail family's three objects: slab, baseplate and bench.

A rail-supported plate is not one object. Its slab stands on two interior
line bearings, those bearings are cut into a steel baseplate, and the
baseplate stands on the bench. This module binds the three scenes into one
group: the slab and the baseplate are offset together by the fixture's
measured placement, the baseplate's top lines meet the slab's rail lines, and
its foot lines meet the bench's rail lines.

The coupling is a line spring on each face, not a point contact: both ends
sample the same physical line, and the stiffness the scenes state is the
legacy Hertz line stiffness at the load the face carries. A slab with no
measured fixture states no baseplate, so the group cannot bind it and the
caller keeps its two-bank plan.
"""
from __future__ import annotations

from ...core.contact_record import ContactRecord
from ...core.constants import STANDARD_GRAVITY
from ...material.si.catalog import resolve_si_material
from ..graph.scene_rail import baseplate_scene, rail_bench_scene
from .model import GroupObject, ObjectPose

_DOWN = (0.0, 0.0, -1.0)
_SIDES = ("left", "right")


def rail_binding(slab_spec, slab, table, table_material,
                 duration_s: float):
    """The rail body's group, or None when its fixture is not measured."""
    if not slab.fixture_footprint_m or not slab.fixture_thickness_m:
        return None
    rail = _rail_port(slab_spec)
    footer = _baseplate(slab, rail)
    if footer is None:
        return None
    objects, holds = _bind(slab, slab_spec, table, table_material,
                           footer, rail, duration_s)
    return objects, holds


class _Footer:
    """The baseplate object and the numbers the bench contact needs."""

    def __init__(self, spec, mass_kg, offset):
        self.spec = spec
        self.mass_kg = mass_kg
        self.offset = offset


def _rail_port(slab_spec):
    """The slab's first rail line: span, length, radius and stiffness."""
    element = next(
        (item for item in slab_spec.elements
         if item.id == "plate"), None
    )
    if element is None:
        return None
    return next(
        (port for port in element.ports
         if port.kind == "line" and port.id.startswith("rail_")), None
    )


def _baseplate(slab, rail):
    if rail is None or rail.length_m is None or rail.radius_m is None:
        return None
    span = abs(rail.position[0]) * 2.0
    steel = resolve_si_material("steel")
    lx, ly = slab.fixture_footprint_m
    gauge = float(slab.fixture_thickness_m)
    mass = max(steel.density_kg_m3 * lx * ly * gauge,
               slab.fixture_mass_kg)
    preload = (slab.mass_kg + mass) * STANDARD_GRAVITY / 2.0
    spec = baseplate_scene(
        footprint_m=(lx, ly), gauge_m=gauge, span_m=span,
        width_m=float(rail.length_m), rail_radius_m=float(rail.radius_m),
        preload_n=preload,
    )
    offset = tuple(float(value) for value in slab.fixture_offset_m)
    return _Footer(spec, mass, offset)


def _bind(slab, slab_spec, table, table_material, footer, rail,
          duration_s):
    pos = ObjectPose(position=(footer.offset[0], footer.offset[1], 0.0))
    objects = [
        GroupObject("b", slab_spec, slab.mass_kg, pos),
        GroupObject("baseplate", footer.spec, footer.mass_kg, pos),
    ]
    holds = list(_line_holds("baseplate.plate.top", "b.plate.rail",
                             slab.mass_kg, duration_s))
    bench = _bench(table, table_material, rail, footer.offset)
    if bench is not None:
        objects.append(bench)
        holds.extend(_line_holds(
            "bench.plate.rail", "baseplate.plate.foot",
            slab.mass_kg + footer.mass_kg, duration_s))
    return tuple(objects), tuple(holds)


def _bench(table, table_material, rail, offset):
    if table is None:
        return None
    spec = rail_bench_scene(
        table_material=_material_name(table, table_material),
        dims_m=table.dims_m, span_m=abs(rail.position[0]) * 2.0,
        width_m=float(rail.length_m), offset_m=offset,
    )
    return GroupObject("bench", spec, table.mass_kg)


def _line_holds(ported: str, support: str, mass_kg: float,
                duration_s: float) -> tuple[ContactRecord, ...]:
    """One sustained line contact per rail side, with its resting load."""
    load = mass_kg * STANDARD_GRAVITY / 2.0
    return tuple(
        ContactRecord.sustained(
            0.0, duration_s, load,
            port_a=f"{ported}_{side}", port_b=f"{support}_{side}",
            normal=_DOWN,
        )
        for side in _SIDES
    )


def _material_name(table, table_material) -> str:
    """The bench's material, preferring the resolved prior when it has one."""
    candidate = getattr(table, "material_prior", None) or table_material
    if candidate is None:
        return table.material
    return getattr(candidate, "name", candidate)
