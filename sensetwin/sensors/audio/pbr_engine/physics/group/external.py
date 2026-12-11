"""One-ended external support intervals and their acoustic junctions."""
from __future__ import annotations

from dataclasses import dataclass
import math

from ...core.contact_record import LoadInterval
from ..graph.contact_profile import ContactProfile
from ..graph.spec import JunctionSpec
from .components import local_ref
from .model import GroupObjectError

_POINT_AREA = frozenset({"point", "area"})


@dataclass(frozen=True)
class ExternalSupportRecord:
    """A kinematic support meeting one member port over absolute intervals."""

    time_s: float
    port: str
    normal: tuple[float, float, float]
    radius_m: float
    external_shape: int | None
    intervals: tuple[LoadInterval, ...]

    def __post_init__(self) -> None:
        _time(self.time_s)
        _port(self.port)
        _normal(self.normal)
        _positive(self.radius_m, "external support radius")
        _shape(self.external_shape)
        _intervals(self.intervals)


@dataclass(frozen=True)
class ActiveSupport:
    """One measured external support compiled for a single event."""

    port: str
    load_n: float
    radius_m: float
    normal: tuple[float, float, float]

    def __post_init__(self) -> None:
        _port(self.port)
        _positive(self.load_n, "external support load")
        _positive(self.radius_m, "external support radius")
        _normal(self.normal)


def active_supports(records, start_s: float, end_s: float) -> tuple:
    """Supports whose intervals cover a whole compiled timeline interval."""
    return tuple(record for record in records
                 if _covers(record, start_s, end_s))


def _covers(record, start_s: float, end_s: float) -> bool:
    return any(
        record.time_s + row.start_s <= start_s + 1.0e-12
        and end_s <= record.time_s + row.start_s + row.duration_s + 1.0e-12
        for row in record.intervals
    )


def compile_supports(records, preloads, objects) -> tuple[ActiveSupport, ...]:
    """Pair every active support with its measured force evidence."""
    members = {member.id: member for member in objects}
    evidence = _evidence(preloads)
    compiled = []
    for record in records:
        measured = _one_evidence(evidence, record.port)
        _validate_member_port(members, record.port)
        compiled.append(ActiveSupport(
            record.port, measured.normal_force_n,
            record.radius_m, record.normal,
        ))
    if set(evidence) != {item.port for item in compiled}:
        raise GroupObjectError(
            "Support pre-loads must cover every active external support"
        )
    return tuple(compiled)


def _evidence(preloads):
    found = {}
    for item in preloads:
        _add_evidence(found, item)
    return found


def _add_evidence(found, item) -> None:
    from ...core.contact_force import MeasuredSupportPreload

    if not isinstance(item, MeasuredSupportPreload):
        raise GroupObjectError(
            "support_preloads must contain MeasuredSupportPreload values"
        )
    if item.port in found:
        raise GroupObjectError(
            "An external support has duplicate pre-loads"
        )
    found[item.port] = item


def _one_evidence(evidence, port):
    item = evidence.get(port)
    if item is None:
        raise GroupObjectError(
            f"External support {port!r} has no measured pre-load"
        )
    return item


def support_junctions(active, objects,
                      bound_ports=()) -> tuple[JunctionSpec, ...]:
    """Validate and compose one rigid-far-side support junction per entry."""
    members = {member.id: member for member in objects}
    ports = [item.port for item in active]
    if len(set(ports)) != len(ports):
        raise GroupObjectError("External support ports must be unique")
    occupied = set(bound_ports) | _own_supports(objects)
    _check_unoccupied(active, members, occupied)
    return tuple(_junction(index, item)
                 for index, item in enumerate(active))


def _check_unoccupied(active, members, occupied) -> None:
    for item in active:
        _validate_member_port(members, item.port)
        if item.port in occupied:
            raise GroupObjectError("External support ports must be unique")


def _own_supports(objects):
    kinds = {"support", "ground", "line_support"}
    return {
        f"{member.id}.{ref}"
        for member in objects for junction in member.spec.junctions
        if junction.kind in kinds for ref in junction.ports
    }


def _validate_member_port(members, ref) -> None:
    member = members.get(ref.partition(".")[0])
    if member is None or local_ref(ref) not in member.spec.support_ports:
        raise GroupObjectError(f"Unknown external support port {ref!r}")
    _validate_port_kind(member, ref)


def _validate_port_kind(member, ref) -> None:
    element_id, _, port_id = local_ref(ref).rpartition(".")
    element = next((item for item in member.spec.elements
                    if item.id == element_id), None)
    if element is None:
        raise GroupObjectError(f"Unknown external support element in {ref!r}")
    port = next((item for item in element.ports if item.id == port_id), None)
    if port is None or port.kind not in _POINT_AREA:
        raise GroupObjectError("External supports need point or area ports")


def _junction(index: int, item: ActiveSupport) -> JunctionSpec:
    return JunctionSpec(
        f"external_support{index}", "support", (item.port,),
        contact_profile=ContactProfile(item.load_n, item.radius_m),
        damping_ns_m=0.0,
    )


def _time(value: float) -> None:
    valid = isinstance(value, (int, float)) and math.isfinite(value)
    if not valid or value < 0.0:
        raise GroupObjectError(
            "An external support needs a finite non-negative time"
        )


def _port(value: str) -> None:
    if not isinstance(value, str) or value.count(".") < 2:
        raise GroupObjectError("An external support needs a namespaced port")


def _shape(value) -> None:
    if value is not None and type(value) is not int:
        raise GroupObjectError("An external shape must be an int or None")


def _normal(value) -> None:
    values = tuple(value)
    if len(values) != 3 or not all(math.isfinite(item) for item in values):
        raise GroupObjectError("An external support needs a finite normal")
    if abs(math.hypot(*values) - 1.0) > 1.0e-6:
        raise GroupObjectError("An external support normal must be unit length")


def _intervals(values) -> None:
    if not isinstance(values, tuple) or not values:
        raise GroupObjectError("An external support needs load intervals")
    _interval_types(values)
    for item in values:
        _interval(item)


def _interval_types(values) -> None:
    if not all(isinstance(item, LoadInterval) for item in values):
        raise GroupObjectError(
            "External support intervals must be LoadIntervals"
        )


def _interval(item: LoadInterval) -> None:
    _finite_interval(item)
    if item.start_s < 0.0 or item.duration_s <= 0.0:
        raise GroupObjectError("External support intervals must be positive")


def _finite_interval(item: LoadInterval) -> None:
    finite = math.isfinite(item.start_s) and math.isfinite(item.duration_s)
    if not finite:
        raise GroupObjectError("External support interval times must be finite")


def _positive(value: float, name: str) -> None:
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise GroupObjectError(f"An {name} must be finite")
    if value <= 0.0:
        raise GroupObjectError(f"An {name} must be positive")
