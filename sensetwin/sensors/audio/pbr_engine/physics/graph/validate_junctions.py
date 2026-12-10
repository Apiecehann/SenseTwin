"""Junction checks for an assembly spec."""
from __future__ import annotations

import math

from .spec import AssemblySpecError, JUNCTION_KINDS, JunctionSpec
from .validate_common import is_positive

_ELEMENT_PORT_MIN = {
    "glue": 2, "ground": 1, "spring": 2, "fluid": 2,
    "support": 1, "line_support": 1, "line_contact": 2, "contact": 2,
    "ring_contact": 2,
}
_LINE_KINDS = frozenset({"line_support", "line_contact"})


def _check_port_count(junction: JunctionSpec, count: int,
                      kind: str) -> None:
    if len(junction.ports) != count:
        raise AssemblySpecError(
            f"junction {junction.id!r}: {kind} takes exactly {count} ports"
        )


def _check_ground(junction: JunctionSpec, refs: dict[str, str]) -> None:
    _check_port_count(junction, 1, "ground")


def _check_positive_pair(junction: JunctionSpec, stiffness: float,
                         damping: float) -> None:
    bad = (not math.isfinite(stiffness) or not math.isfinite(damping)
           or stiffness < 0.0 or damping < 0.0)
    if bad:
        raise AssemblySpecError(
            f"junction {junction.id!r}: {junction.kind} values must be "
            "finite and non-negative"
        )


def _check_spring(junction: JunctionSpec, refs: dict[str, str]) -> None:
    stiffness = junction.stiffness_n_m or 0.0
    damping = junction.damping_ns_m or 0.0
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


def _check_fluid_damping(junction: JunctionSpec) -> None:
    damping = junction.damping_ns_m
    if damping is None:
        return
    value = float(damping)
    if not math.isfinite(value) or value < 0.0:
        raise AssemblySpecError(
            f"junction {junction.id!r}: fluid damping must be finite "
            "and non-negative"
        )


def _check_fluid_inertance(junction: JunctionSpec) -> None:
    inertance = junction.inertance_kg_m4
    if inertance is None:
        return
    value = float(inertance)
    if not math.isfinite(value) or value < 0.0:
        raise AssemblySpecError(
            f"junction {junction.id!r}: fluid inertance must be finite "
            "and non-negative"
        )


def _check_fluid_signs(junction: JunctionSpec) -> None:
    if junction.signs and len(junction.signs) != len(junction.ports):
        raise AssemblySpecError(
            f"junction {junction.id!r}: signs must match the port count"
        )


def _check_fluid_ports(junction: JunctionSpec, refs: dict[str, str]) -> None:
    if any(kind == "point"
           for kind in (refs[ref] for ref in junction.ports)):
        raise AssemblySpecError(
            f"junction {junction.id!r}: fluid ports must be area or volume"
        )


def _check_fluid(junction: JunctionSpec, refs: dict[str, str]) -> None:
    _check_fluid_volume(junction)
    _check_fluid_damping(junction)
    _check_fluid_inertance(junction)
    _check_fluid_signs(junction)
    _check_fluid_ports(junction, refs)


def _check_profile_or_values(junction: JunctionSpec) -> None:
    """A contact or a support states a profile, or explicit values."""
    stiffness = junction.stiffness_n_m or 0.0
    damping = junction.damping_ns_m or 0.0
    _check_positive_pair(junction, stiffness, damping)
    if junction.contact_profile is None and not (stiffness or damping):
        raise AssemblySpecError(
            f"junction {junction.id!r}: {junction.kind} needs a profile or "
            "explicit stiffness/damping"
        )


def _check_support(junction: JunctionSpec, refs: dict[str, str]) -> None:
    _check_port_count(junction, 1, "support")
    _check_profile_or_values(junction)


def _check_line_support(junction: JunctionSpec,
                        refs: dict[str, str]) -> None:
    _check_port_count(junction, 1, "line_support")
    stiffness = junction.line_stiffness_n_m2 or 0.0
    damping = junction.line_damping_ns_m2 or 0.0
    _check_positive_pair(junction, stiffness, damping)
    if stiffness == 0.0 and damping == 0.0:
        raise AssemblySpecError(
            f"junction {junction.id!r}: line_support needs positive "
            "stiffness or damping"
        )
    if refs[junction.ports[0]] != "line":
        raise AssemblySpecError(
            f"junction {junction.id!r}: line_support needs a line port"
        )


def _check_contact(junction: JunctionSpec, refs: dict[str, str]) -> None:
    _check_port_count(junction, 2, "contact")
    _check_profile_or_values(junction)


def _check_line_contact(junction: JunctionSpec,
                        refs: dict[str, str]) -> None:
    _check_port_count(junction, 2, "line_contact")
    stiffness = junction.line_stiffness_n_m2 or 0.0
    damping = junction.line_damping_ns_m2 or 0.0
    _check_positive_pair(junction, stiffness, damping)
    if stiffness == 0.0 and damping == 0.0:
        raise AssemblySpecError(
            f"junction {junction.id!r}: line_contact needs positive "
            "stiffness or damping"
        )
    if any(refs[ref] != "line" for ref in junction.ports):
        raise AssemblySpecError(
            f"junction {junction.id!r}: line_contact needs two line ports"
        )


def _check_ring_contact(junction: JunctionSpec,
                        refs: dict[str, str]) -> None:
    _check_port_count(junction, 2, "ring_contact")
    _check_profile_or_values(junction)
    kinds = [refs[ref] for ref in junction.ports]
    if kinds.count("ring") != 1 or any(
            kind not in {"ring", "point", "area"} for kind in kinds):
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


def validate_junction(junction: JunctionSpec,
                      refs: dict[str, str]) -> None:
    """Validate one junction against the assembly's port index."""
    if not junction.id:
        raise AssemblySpecError("Every junction needs a non-empty string id")
    if junction.kind not in JUNCTION_KINDS:
        raise AssemblySpecError(
            f"junction {junction.id!r}: unknown kind {junction.kind!r}"
        )
    if (junction.contact_profile is not None
            and junction.kind not in {"contact", "support", "ring_contact"}):
        raise AssemblySpecError(
            f"junction {junction.id!r}: only a contact, ring contact or "
            "support takes a contact profile"
        )
    if ((junction.line_stiffness_n_m2 is not None
         or junction.line_damping_ns_m2 is not None)
            and junction.kind not in _LINE_KINDS):
        raise AssemblySpecError(
            f"junction {junction.id!r}: only a line junction takes line "
            "stiffness or damping"
        )
    minimum = _ELEMENT_PORT_MIN[junction.kind]
    if len(junction.ports) < minimum:
        raise AssemblySpecError(
            f"junction {junction.id!r}: {junction.kind} needs at least "
            f"{minimum} ports"
        )
    for ref in junction.ports:
        if ref not in refs:
            raise AssemblySpecError(
                f"junction {junction.id!r}: unknown port reference {ref!r}"
            )
    check = _JUNCTION_CHECKS.get(junction.kind)
    if check is not None:
        check(junction, refs)
