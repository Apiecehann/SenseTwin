"""Support ports: the places a scene says another object may meet it.

A contact port says where a strike lands. A support port says where the object
may be bound: the face it rests on, the rim it can be set into, the line a rail
carries. The two sets coincide for most objects today, because a thin plate has
one set of face points, and they separate as soon as a family grows a foot of
its own.
"""
from __future__ import annotations

from .spec import AssemblySpec, AssemblySpecError

_BINDABLE = frozenset({"point", "area", "ring", "line"})


def validate_support_ports(spec: AssemblySpec, refs: dict[str, str]) -> None:
    """Every support port names a declared, bindable port exactly once."""
    for ref in _unique(spec.support_ports):
        _bindable(ref, refs)


def _unique(ports: tuple[str, ...]) -> tuple[str, ...]:
    kept = tuple(dict.fromkeys(ports))
    if len(kept) != len(ports):
        raise AssemblySpecError("Support ports must be unique")
    return kept


def _bindable(ref: str, refs: dict[str, str]) -> None:
    kind = refs.get(ref)
    if kind is None:
        raise AssemblySpecError(f"Unknown support port {ref!r}")
    if kind not in _BINDABLE:
        raise AssemblySpecError(
            f"Support port {ref!r} is a {kind} port, which no contact binds"
        )
