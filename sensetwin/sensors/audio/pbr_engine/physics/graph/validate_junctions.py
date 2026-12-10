"""Junction checks for an assembly spec."""
from __future__ import annotations

import math

from .spec import AssemblySpecError, JUNCTION_KINDS, JunctionSpec
from .validate_common import is_positive
from .validate_contact import validate_contact_junction
from .validate_frame_line import validate_frame_line_junction

_ELEMENT_PORT_MIN = {
    "glue": 2, "ground": 1, "spring": 2, "fluid": 2,
    "support": 1, "line_support": 1, "line_contact": 2, "contact": 2,
    "ring_contact": 2,
}
_LINE_KINDS = frozenset({"line_support", "line_contact"})
_CONTACT_KINDS = frozenset({"contact", "support", "ring_contact"})
_CONTACT_FIELDS = frozenset(
    {"stiffness_n_m", "damping_ns_m", "contact_profile"}
)
_ALLOWED_FIELDS = {
    "glue": frozenset(),
    "ground": frozenset(),
    "spring": frozenset({"stiffness_n_m", "damping_ns_m"}),
    "fluid": frozenset({"volume_m3", "signs", "damping_ns_m",
                        "inertance_kg_m4"}),
    "support": _CONTACT_FIELDS,
    "contact": _CONTACT_FIELDS,
    "ring_contact": _CONTACT_FIELDS,
    "line_support": frozenset(
        {"line_stiffness_n_m2", "line_damping_ns_m2"}
    ),
    "line_contact": frozenset(
        {"line_stiffness_n_m2", "line_damping_ns_m2"}
    ),
}
_OPTIONAL_FIELDS = frozenset({
    "stiffness_n_m", "damping_ns_m", "volume_m3", "signs",
    "contact_profile", "inertance_kg_m4", "line_stiffness_n_m2",
    "line_damping_ns_m2",
})


def _check_port_count(junction: JunctionSpec, count: int,
                      kind: str) -> None:
    if len(junction.ports) != count:
        raise AssemblySpecError(
            f"junction {junction.id!r}: {kind} takes exactly {count} ports"
        )


def _check_ground(junction: JunctionSpec, refs: dict[str, str]) -> None:
    _check_port_count(junction, 1, "ground")


def _nonnegative_finite(value: float) -> bool:
    return math.isfinite(value) and value >= 0.0


def _value_or_zero(value):
    return value or 0.0


def _check_positive_pair(junction: JunctionSpec, stiffness: float,
                         damping: float) -> None:
    valid = (_nonnegative_finite(stiffness)
             and _nonnegative_finite(damping))
    if not valid:
        raise AssemblySpecError(
            f"junction {junction.id!r}: {junction.kind} values must be "
            "finite and non-negative"
        )


def _check_spring(junction: JunctionSpec, refs: dict[str, str]) -> None:
    stiffness = _value_or_zero(junction.stiffness_n_m)
    damping = _value_or_zero(junction.damping_ns_m)
    _check_positive_pair(junction, stiffness, damping)
    if stiffness == 0.0 and damping == 0.0:
        raise AssemblySpecError(
            f"junction {junction.id!r}: spring needs positive stiffness "
            "or damping"
        )


def _check_fluid_volume(junction: JunctionSpec) -> None:
    if not is_positive(junction.volume_m3):
        raise AssemblySpecError(
            f"junction {junction.id!r}: fluid needs a positive volume_m3"
        )


def _check_optional_nonnegative(junction: JunctionSpec, name: str,
                                label: str) -> None:
    value = getattr(junction, name)
    if value is None:
        return
    if not _nonnegative_finite(float(value)):
        raise AssemblySpecError(
            f"junction {junction.id!r}: fluid {label} must be finite "
            "and non-negative"
        )


def _check_fluid_damping(junction: JunctionSpec) -> None:
    _check_optional_nonnegative(junction, "damping_ns_m", "damping")


def _check_fluid_inertance(junction: JunctionSpec) -> None:
    _check_optional_nonnegative(junction, "inertance_kg_m4", "inertance")


def _check_fluid_signs(junction: JunctionSpec) -> None:
    if junction.signs and len(junction.signs) != len(junction.ports):
        raise AssemblySpecError(
            f"junction {junction.id!r}: signs must match the port count"
        )


def _check_fluid_ports(junction: JunctionSpec, refs: dict[str, str]) -> None:
    kinds = {refs[ref] for ref in junction.ports}
    if not kinds <= {"area", "volume"}:
        raise AssemblySpecError(
            f"junction {junction.id!r}: fluid ports must be area or volume"
        )


def _check_fluid(junction: JunctionSpec, refs: dict[str, str]) -> None:
    _check_fluid_volume(junction)
    _check_fluid_damping(junction)
    _check_fluid_inertance(junction)
    _check_fluid_signs(junction)
    _check_fluid_ports(junction, refs)


def _has_explicit_values(junction: JunctionSpec) -> bool:
    stiffness = _value_or_zero(junction.stiffness_n_m)
    damping = _value_or_zero(junction.damping_ns_m)
    return bool(stiffness or damping)


def _check_profile_or_values(junction: JunctionSpec) -> None:
    """A contact or a support states a profile, or explicit values."""
    stiffness = _value_or_zero(junction.stiffness_n_m)
    damping = _value_or_zero(junction.damping_ns_m)
    _check_positive_pair(junction, stiffness, damping)
    missing = junction.contact_profile is None
    if missing and not _has_explicit_values(junction):
        raise AssemblySpecError(
            f"junction {junction.id!r}: {junction.kind} needs a profile or "
            "explicit stiffness/damping"
        )


def _check_support(junction: JunctionSpec, refs: dict[str, str]) -> None:
    _check_port_count(junction, 1, "support")
    _check_profile_or_values(junction)


def _check_line_stiffness(junction: JunctionSpec) -> None:
    stiffness = junction.line_stiffness_n_m2
    if stiffness is not None and not is_positive(stiffness):
        raise AssemblySpecError(
            f"junction {junction.id!r}: line stiffness must be positive "
            "and finite"
        )


def _check_line_values(junction: JunctionSpec) -> None:
    stiffness = _value_or_zero(junction.line_stiffness_n_m2)
    damping = _value_or_zero(junction.line_damping_ns_m2)
    _check_line_stiffness(junction)
    _check_positive_pair(junction, stiffness, damping)
    if not (stiffness or damping):
        raise AssemblySpecError(
            f"junction {junction.id!r}: {junction.kind} needs positive "
            "stiffness or damping"
        )


def _check_line_ports(junction: JunctionSpec, refs: dict[str, str],
                      count: int) -> None:
    if any(refs[ref] != "line" for ref in junction.ports):
        raise AssemblySpecError(
            f"junction {junction.id!r}: {junction.kind} needs {count} "
            "line ports"
        )


def _check_line_support(junction: JunctionSpec,
                        refs: dict[str, str]) -> None:
    _check_port_count(junction, 1, "line_support")
    _check_line_values(junction)
    _check_line_ports(junction, refs, 1)


def _check_contact(junction: JunctionSpec, refs: dict[str, str]) -> None:
    _check_port_count(junction, 2, "contact")
    _check_profile_or_values(junction)


def _check_line_contact(junction: JunctionSpec,
                        refs: dict[str, str]) -> None:
    _check_port_count(junction, 2, "line_contact")
    _check_line_values(junction)
    _check_line_ports(junction, refs, 2)


def _valid_ring_contact_kinds(kinds: list[str]) -> bool:
    return kinds.count("ring") == 1 and all(
        kind in {"ring", "point", "area"} for kind in kinds
    )


def _check_ring_contact(junction: JunctionSpec,
                        refs: dict[str, str]) -> None:
    _check_port_count(junction, 2, "ring_contact")
    _check_profile_or_values(junction)
    kinds = [refs[ref] for ref in junction.ports]
    if not _valid_ring_contact_kinds(kinds):
        raise AssemblySpecError(
            f"junction {junction.id!r}: ring_contact needs one ring and "
            "one point or area port"
        )


_JUNCTION_CHECKS = {
    "ground": _check_ground,
    "spring": _check_spring,
    "fluid": _check_fluid,
    "support": _check_support,
    "line_support": _check_line_support,
    "line_contact": _check_line_contact,
    "contact": _check_contact,
    "ring_contact": _check_ring_contact,
}


def _is_stated(value) -> bool:
    return value is not None and value != ()


def _reject_foreign_field(junction: JunctionSpec, name: str,
                          allowed: frozenset[str]) -> None:
    if name not in allowed and _is_stated(getattr(junction, name)):
        raise AssemblySpecError(
            f"junction {junction.id!r}: {junction.kind} does not take {name}"
        )


def _validate_allowed_fields(junction: JunctionSpec) -> None:
    allowed = _ALLOWED_FIELDS[junction.kind]
    for name in _OPTIONAL_FIELDS:
        _reject_foreign_field(junction, name, allowed)


def _validate_junction_identity(junction: JunctionSpec) -> None:
    if not junction.id:
        raise AssemblySpecError("Every junction needs a non-empty string id")
    if junction.kind not in JUNCTION_KINDS:
        raise AssemblySpecError(
            f"junction {junction.id!r}: unknown kind {junction.kind!r}"
        )


def _check_minimum_ports(junction: JunctionSpec) -> None:
    minimum = _ELEMENT_PORT_MIN[junction.kind]
    if len(junction.ports) < minimum:
        raise AssemblySpecError(
            f"junction {junction.id!r}: {junction.kind} needs at least "
            f"{minimum} ports"
        )


def _validate_junction_refs(junction: JunctionSpec,
                            refs: dict[str, str]) -> None:
    for ref in junction.ports:
        if ref not in refs:
            raise AssemblySpecError(
                f"junction {junction.id!r}: unknown port reference {ref!r}"
            )


def validate_junction(junction: JunctionSpec,
                      refs: dict[str, str]) -> None:
    """Validate one junction against the assembly's port index."""
    _validate_junction_identity(junction)
    _validate_allowed_fields(junction)
    _check_minimum_ports(junction)
    _validate_junction_refs(junction, refs)
    validate_contact_junction(junction, refs)
    validate_frame_line_junction(junction, refs)
    check = _JUNCTION_CHECKS.get(junction.kind)
    if check is not None:
        check(junction, refs)
