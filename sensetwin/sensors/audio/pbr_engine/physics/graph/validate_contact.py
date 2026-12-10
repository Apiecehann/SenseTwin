"""Contact-junction identity and port-kind checks."""
from __future__ import annotations

from .spec import AssemblySpecError, JunctionSpec

_CONTACT_PORT_KINDS = frozenset({"point", "area"})


def validate_contact_junction(junction: JunctionSpec,
                              refs: dict[str, str]) -> None:
    """Reject a contact that names one port twice or non-scalar faces.

    A contact joins two distinct point or area ports. Other junction kinds,
    including a glue between two ports of one element, keep their own rules.
    """
    if junction.kind != "contact":
        return
    _check_unique_ports(junction)
    _check_port_kinds(junction, refs)


def _check_unique_ports(junction: JunctionSpec) -> None:
    if len(set(junction.ports)) != len(junction.ports):
        raise AssemblySpecError(
            f"junction {junction.id!r}: contact cannot reference the same "
            "port twice"
        )


def _check_port_kinds(junction: JunctionSpec, refs: dict[str, str]) -> None:
    if any(refs[ref] not in _CONTACT_PORT_KINDS for ref in junction.ports):
        raise AssemblySpecError(
            f"junction {junction.id!r}: contact needs point or area ports"
        )
