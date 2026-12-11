"""Bind a telemetry pair into the groups a render listens to.

A telemetry observation names two bodies and the bench beside them, but no
ports and no relative placement. This module states that binding: each body
becomes a group member from its own scene, the receiver's support boundary
binds it to the table object, and each event's point picks the nearest port
its own object's scene opens. Member poses are the identity, because a
telemetry observation states no relative placement.

The families that have not migrated keep the two-body plan. ``LEGACY_RULES``
names that remaining fallback rather than guessing at it: an open vessel
needs an object its own scene cannot bind yet, which is the work of its
migration round. The rail map is the third object: the slab, its baseplate
and the bench are one group bound by the fixture's own measured lines.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from ...core.contact_record import ContactRecord
from ..graph import body_scene
from ..graph.scene_table import table_scene
from ..graph.spec import PortSpec
from .model import GroupObject, ObjectPose
from .rail import rail_binding

# Every current scene can bind another object through its support ports.
LEGACY_RULES = frozenset()
_IDENT = ObjectPose()


@dataclass(frozen=True)
class TelemetryBinding:
    """The groups a telemetry pair forms, or the reason it stays two-body."""

    objects: tuple[GroupObject, ...] = ()
    holds: tuple[ContactRecord, ...] = ()
    records: tuple[ContactRecord, ...] = ()
    legacy: tuple[str, ...] = ()

    @property
    def available(self) -> bool:
        return not self.legacy


def bind_groups(a, b, table, events, *, mat_a, mat_b, table_material,
                contact_radius_m: float | None, duration_s: float,
                ) -> TelemetryBinding:
    """Bind one observation's pair, bench and events into groups."""
    legacy = _legacy_rules(a, b, table, mat_a, mat_b, table_material,
                           contact_radius_m)
    if legacy:
        return TelemetryBinding(legacy=legacy)
    points_a = _points(events, a, "point_a")
    points_b = _points(events, b, "point_b")
    spec_a = _spec(a, mat_a, b, mat_b, table, points_a, contact_radius_m)
    spec_b = _spec(b, mat_b, a, mat_a, table, points_b, contact_radius_m)
    records = tuple(
        _record(event, spec_a, spec_b, point_a, point_b)
        for event, point_a, point_b in zip(events, points_a, points_b)
    )
    if b.support_boundary == "rail_supported":
        return _rail(spec_a, spec_b, a, b, table, table_material, records,
                     duration_s)
    objects = [GroupObject("a", spec_a, a.mass_kg, _IDENT),
               GroupObject("b", spec_b, b.mass_kg, _IDENT)]
    holds = ()
    if table is not None and b.support_boundary == "table_resting":
        holds, spec_t = _holds(b, table, spec_b, duration_s)
        objects.append(GroupObject("table", spec_t, table.mass_kg, _IDENT))
    return TelemetryBinding(tuple(objects), holds, records)


def _rail(spec_a, spec_b, a, b, table, table_material, records,
          duration_s) -> TelemetryBinding:
    """The slab, its measured baseplate and the bench as one group."""
    binding = rail_binding(spec_b, b, table, table_material, duration_s)
    if binding is None:
        return TelemetryBinding(legacy=("rail_fixture_absent",))
    objects, holds = binding
    return TelemetryBinding(
        (GroupObject("a", spec_a, a.mass_kg, _IDENT),) + tuple(objects),
        holds, records)


def _points(events, geom, attribute: str):
    """The strike point of every event in the object's own frame."""
    default = body_scene.default_strike_point(geom)
    if not events:
        return (default,)
    return tuple(getattr(event, attribute) or default for event in events)


def _legacy_rules(a, b, table, mat_a, mat_b, table_material,
                  contact_radius_m) -> tuple[str, ...]:
    """The rules that keep this pair on the two-body plan."""
    rules = [_rule(a, mat_a, b, mat_b, table, contact_radius_m),
             _rule(b, mat_b, a, mat_a, table, contact_radius_m)]
    if table is not None:
        rules.append(_rule(table, table_material, b, mat_b, None,
                           contact_radius_m))
    found = set()
    for rule in rules:
        if rule is None or rule in LEGACY_RULES:
            found.add(rule or "no_scene")
    if table is not None and not _binds(table, table_material, b, mat_b,
                                        contact_radius_m):
        found.add("table_shape")
    return tuple(sorted(found))


def _binds(geom, mat, other, other_mat, contact_radius_m) -> bool:
    """Whether the table's own scene states a place to be bound."""
    context = _context(geom, mat, other, other_mat, None,
                       [body_scene.default_strike_point(geom)],
                       contact_radius_m)
    try:
        return body_scene.binds(context)
    except body_scene.SceneUnavailable:
        return False


def _context(geom, mat, other, other_mat, table, points, contact_radius_m):
    return body_scene.BodyContext(
        geom=geom, mat=mat,
        points=body_scene.contact_points(geom, points),
        support_table=table, contact_load=(other, other_mat),
        resolved_contact=contact_radius_m is not None,
        contact_radius_m=contact_radius_m,
        bound=True,
    )


def _rule(geom, mat, other, other_mat, table, contact_radius_m) -> str | None:
    """The scene rule that owns a body, or None when none accepts it."""
    context = _context(geom, mat, other, other_mat, table,
                       [body_scene.default_strike_point(geom)],
                       contact_radius_m)
    try:
        return body_scene.match_rule(context).name
    except body_scene.SceneUnavailable:
        return None


def _spec(geom, mat, other, other_mat, table, points, contact_radius_m):
    """A body's scene, opening a port at each strike point."""
    return body_scene.body_spec(
        _context(geom, mat, other, other_mat, table, points,
                 contact_radius_m))


def _holds(b, table, spec_b, duration_s):
    """The receiver's support boundary, bound to the table object.

    The curvature radius is the pair's dual value, stated on the table's
    port: the receiver's port stays flat because the same port may also be
    the face a strike names, and a contact's radius is the series
    combination of its two faces.
    """
    spec_t = table_scene(
        material=_material_name(table), dims_m=table.dims_m,
        thickness_m=table.dims_m[2],
    )
    ref_b, _ = _nearest_support(spec_b, (0.0, 0.0, 0.0))
    ref_t, port_t = _nearest_support(spec_t, (0.0, 0.0, 0.0))
    spec_t = with_radius(spec_t, ref_t, _dual_radius(b, table))
    return (ContactRecord.sustained(
        0.0, duration_s, b.mass_kg * _gravity(),
        port_a=_namespaced("b", ref_b), port_b=_namespaced("table", ref_t),
        normal=_press_normal(port_t), source="telemetry",
    ),), spec_t


def _material_name(table) -> str:
    prior = table.material_prior
    return prior.name if prior is not None else table.material


def _record(event, spec_a, spec_b, point_a, point_b) -> ContactRecord:
    """One event as a contact record on its objects' nearest ports."""
    ref_a = _nearest(spec_a, spec_a.contact_ports, point_a)
    ref_b = _nearest(spec_b, spec_b.contact_ports, point_b)
    return ContactRecord(
        time_s=event.time_s, port_a=_namespaced("a", ref_a),
        port_b=_namespaced("b", ref_b),
        normal=_press_normal(_port(spec_b, ref_b)), source="telemetry",
    )


def _namespaced(member_id: str, ref: str) -> str:
    """A member's own port reference in the group's namespace."""
    return f"{member_id}.{ref}"


def _gravity() -> float:
    from ...core.constants import STANDARD_GRAVITY

    return STANDARD_GRAVITY


def _dual_radius(a, b) -> float:
    from ...core.contact_law import _contact_radius

    return _contact_radius(a, b)


def _nearest_support(spec, point):
    """The member's support port nearest a point."""
    ref = _nearest(spec, spec.support_ports, point)
    return ref, _port(spec, ref)


def _ports(spec) -> dict[str, PortSpec]:
    return {
        f"{element.id}.{port.id}": port
        for element in spec.elements
        for port in element.ports
    }


def _port(spec, ref) -> PortSpec:
    port = _ports(spec).get(ref)
    if port is None:
        raise ValueError(f"Scene port {ref!r} does not exist")
    return port


def _nearest(spec, refs, point) -> str:
    """The port of a scene nearest a point in that object's own frame."""
    if not refs:
        raise ValueError(
            f"A member of scene {spec.name!r} opens no port to bind"
        )
    ports = _ports(spec)
    return min(refs, key=lambda ref: _distance(ports[ref].position, point))


def _distance(port_position, point) -> float:
    zipped = zip(port_position, point or (0.0, 0.0, 0.0))
    return math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zipped))


def _press_normal(port) -> tuple[float, float, float]:
    """The force on the ported body: into the face its port sits on."""
    values = tuple(-float(value) for value in port.normal)
    norm = math.sqrt(sum(value * value for value in values))
    if norm <= 0.0:
        raise ValueError(f"Port {port.id!r} states no normal")
    return tuple(value / norm for value in values)


def with_radius(spec, ref, radius):
    """A scene with one port given the pair's dual curvature radius."""
    element_id, _, port_id = ref.rpartition(".")
    elements = []
    for element in spec.elements:
        if element.id == element_id:
            element = replace(element, ports=tuple(
                replace(port, radius_m=radius) if port.id == port_id else port
                for port in element.ports
            ))
        elements.append(element)
    return replace(spec, elements=tuple(elements))
