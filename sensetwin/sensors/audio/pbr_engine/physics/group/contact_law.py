"""Per-event contact laws for authored groups and their ported elements."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from ...core.contact_record import ContactRecord
from ...material.si.catalog import resolve_si_material
from ..bank import ModalBank
from ..contact_models import contact_model_for_element
from ..graph.port_signal import drive_row
from ..graph.spec import PortSpec, split_port_ref
from ..impact.contact_plan import compile_contact_plan
from ..impact.fields import CompiledContact, CompiledImpactPlan, ImpactEvent
from ..modal.plate import _participating_mass
from .components import object_of
from .model import GroupObjectError
from .plan import CompiledGroup, CompiledGroupPlan

_BOUNDARIES = {
    "clamped": "edge_clamped",
    "simply_supported": "free",
    "free": "free",
    "rigid": "fixed_static",
}


@dataclass(frozen=True)
class GroupContactBody:
    """One event endpoint's authored material, geometry and port pickup."""

    material: object
    mass_kg: float
    dims_m: tuple[float, float, float]
    wall_thickness_m: float
    contact_radius_m: float | None
    is_static: bool
    environment: str
    contact_model: str
    bank: ModalBank
    position_m: tuple[float, float, float]
    support_boundary: str = "free"
    face_indentation: bool = False
    floor_radius_m: float | None = None

    @property
    def area_m2(self) -> float:
        x, y, _ = self.dims_m
        if self.contact_model in {"sphere", "cylinder", "bowl", "vessel"}:
            return math.pi * x * x
        return x * y

    @property
    def radius_m(self) -> float:
        return math.sqrt(self.area_m2 / math.pi)

    @property
    def curvature_m(self) -> float:
        return self.contact_radius_m


def compile_group_contact_law(plan: CompiledGroupPlan, events, *,
                              contact_kd=None) -> CompiledImpactPlan:
    """Compile each strike against the two elements its own ports name."""
    contacts = []
    transit = 0.0
    enclosure = []
    for event in events:
        contact = _contact_record(event, plan.events)
        first = resolve_contact_body(plan, contact.port_a)
        second = resolve_contact_body(plan, contact.port_b)
        _check_drive(plan, contact)
        radius = series_radius(first, second)
        impact = _impact_event(event, contact, first, second, contact_kd)
        compiled = compile_contact_plan(
            first.material, second.material, first, second,
            first.bank, second.bank, (impact,),
            pair_contact_radius_m=radius, resolved_geometry=True,
            scale_bank_pickups=False, shared_motion=True,
        )
        contacts.extend(compiled.contacts)
        transit = max(transit, compiled.acoustic_transit_s)
        if compiled.enclosure_work_j:
            enclosure.extend(compiled.enclosure_work_j)
    return CompiledImpactPlan(_empty_bank(), _empty_bank(), tuple(contacts),
                              transit, True,
                              enclosure_work_j=tuple(enclosure))


def resolve_contact_body(plan: CompiledGroupPlan,
                         ref: str) -> GroupContactBody:
    """Resolve a namespaced port to its member, element and group-bank row."""
    from ..graph.pose import port_group_position

    owner = _owner(plan, ref)
    element_id, port_id = split_port_ref(ref)
    element = _element(owner.compiled.spec, element_id)
    port = _port(element, port_id)
    model = contact_model_for_element(element)
    _check_capability(model, port, ref)
    row = owner.compiled.port_rows.get(ref)
    if row is None:
        raise GroupObjectError(f"Port {ref!r} has no group pickup row")
    bank = replace(
        owner.compiled.bank,
        per_event_pickup_gains=(
            owner.compiled.bank.per_event_pickup_gains[row:row + 1].copy()),
        mass_normalized_drives=True,
    )
    thickness = element.thickness_m or element.dims_m[2]
    return GroupContactBody(
        resolve_si_material(element.material), _member(plan, ref).mass_kg,
        _dims(element, thickness), thickness, port.radius_m,
        _member(plan, ref).is_static, element.environment, model, bank,
        tuple(port_group_position(port)), _BOUNDARIES[element.boundary],
    )


def series_radius(first: GroupContactBody,
                  second: GroupContactBody) -> float:
    """The two stated port curvatures in series, with no shape fallback."""
    values = (first.contact_radius_m, second.contact_radius_m)
    if any(value is not None
           and (not math.isfinite(value) or value <= 0.0) for value in values):
        raise GroupObjectError("Contact curvature must be positive and finite")
    inverse = sum(1.0 / value for value in values if value is not None)
    if inverse <= 0.0:
        raise GroupObjectError("At least one contact port needs curvature")
    return 1.0 / inverse


def _contact_record(event, records) -> ContactRecord:
    record = getattr(event, "contact", event)
    _check_record(record, records)
    return record


def _check_record(record, records) -> None:
    if not isinstance(record, ContactRecord):
        raise GroupObjectError("A group contact law reads contact records")
    if record not in records:
        raise GroupObjectError(
            "An event's contact is absent from its group plan")
    _check_record_kind(record)


def _check_record_kind(record) -> None:
    if record.kind != "strike":
        raise GroupObjectError("A group contact law compiles strikes only")


def _impact_event(event, record, first, second, contact_kd):
    energy = float(getattr(event, "energy_j", 0.0))
    speed = (record.impulse_ns / _reduced_mass(first, second)
             if record.measured_load is not None
             else _event_speed(event, energy, first, second))
    kd = getattr(event, "contact_kd", None)
    return ImpactEvent(
        record.time_s, speed, second.position_m, energy,
        point_a=first.position_m,
        position_m=second.position_m,
        normal=record.normal,
        contact_kd=contact_kd if kd is None else kd,
        measured_load=record.measured_load,
        load_intervals=record.load_intervals,
    )


def _event_speed(event, energy, first, second) -> float:
    if energy <= 0.0:
        raise GroupObjectError(
            "A group contact law needs positive event energy")
    speed = float(getattr(event, "v_impact_m_s", 0.0) or 0.0)
    if speed > 0.0:
        return speed
    return math.sqrt(2.0 * energy / _reduced_mass(first, second))


def _reduced_mass(first, second):
    masses = [_participating_mass(body.material, body, other)
              for body, other in ((first, second), (second, first))]
    inverse = sum(0.0 if body.is_static else 1.0 / mass
                  for body, mass in zip((first, second), masses))
    if inverse <= 0.0:
        raise GroupObjectError(
            "Two fixed bodies have no impact degree of freedom")
    return 1.0 / inverse


def _owner(plan, ref):
    identity = object_of(ref)
    for owner in plan.groups:
        if any(member.id == identity for member in owner.group.members):
            return owner
    raise GroupObjectError(f"Contact port {ref!r} names no compiled group")


def _member(plan, ref):
    owner = _owner(plan, ref)
    identity = object_of(ref)
    return next(member for member in owner.group.members
                if member.id == identity)


def _element(spec, element_id):
    for element in spec.elements:
        if element.id == element_id:
            return element
    raise GroupObjectError(f"Contact element {element_id!r} was not compiled")


def _port(element, port_id):
    for port in element.ports:
        if port.id == port_id:
            return port
    raise GroupObjectError(f"Contact port {port_id!r} was not compiled")


def _check_capability(model, port: PortSpec, ref: str) -> None:
    if model == "generic":
        raise GroupObjectError(
            f"Element at {ref!r} has no supported contact model")
    _check_port_capability(port, ref)


def _check_port_capability(port: PortSpec, ref: str) -> None:
    if port.kind != "point":
        raise GroupObjectError(f"Contact port {ref!r} must be a point")
    if port.radius_m is not None and port.radius_m <= 0.0:
        raise GroupObjectError(f"Contact port {ref!r} has invalid curvature")


def _dims(element, thickness):
    x, y, _ = element.dims_m
    return x, y, thickness


def _check_drive(plan, record: ContactRecord) -> None:
    for ref in (record.port_a, record.port_b):
        try:
            drive_row(_owner(plan, ref).compiled, record, ref,
                      plan.validate_geometry)
        except ValueError as error:
            raise GroupObjectError(str(error)) from error


def _empty_bank():
    import numpy as np
    return ModalBank(np.zeros(0), np.zeros(0), np.zeros(0),
                     np.zeros(0, dtype=complex), np.zeros((0, 0)), (),
                     np.zeros(0))
