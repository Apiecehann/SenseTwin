"""Route physical 3D contact traction to one or two assembled modal banks.

The ported body B receives +F and the reaction body A receives -F in one
shared contact frame (port A's frame for record routing). A same-group
contact therefore drives the difference
of its two vector rows; a cross-group strike gives each bank its opposite
single-ended drive. No scalar normal pickup is reused as a tangent.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..graph.assemble import CompiledAssembly
from ..graph.spec import AssemblySpecError
from ..graph.traction import (
    assembly_traction_frame,
    assembly_traction_map,
    traction_modal_drive,
)
from .components import object_of
from .model import GroupObjectError
from .routing import strike_record


def _map(value) -> np.ndarray:
    array = np.array(value, dtype=float, copy=True)
    if array.ndim != 2 or array.shape[1] != 3:
        raise GroupObjectError("Traction rows must have shape (n_modes, 3)")
    if not np.all(np.isfinite(array)):
        raise GroupObjectError("Traction rows must be finite")
    array.setflags(write=False)
    return array


def _route_rows(rows, signs) -> tuple:
    if not rows or len(rows) != len(signs):
        raise GroupObjectError("A traction route needs rows and signs")
    checked = tuple(_map(row) for row in rows)
    if len({row.shape[0] for row in checked}) != 1:
        raise GroupObjectError("One traction route needs one mode count")
    return checked


@dataclass(frozen=True)
class RoutedTraction:
    """One group's signed vector modal rows for one physical contact."""

    group: str
    rows: tuple[np.ndarray, ...]
    signs: tuple[float, ...]
    event: int = 0

    def __post_init__(self) -> None:
        if not self.group:
            raise GroupObjectError("A traction route needs a group")
        if not isinstance(self.event, int) or self.event < 0:
            raise GroupObjectError(
                "A traction event index must be non-negative")
        object.__setattr__(self, "rows", _route_rows(self.rows, self.signs))
        object.__setattr__(self, "signs", tuple(float(s) for s in self.signs))

    def modal_drive(self, force_n) -> np.ndarray:
        """The signed generalized modal force for a shared-frame 3D force."""
        drives = [sign * traction_modal_drive(row, force_n)
                  for sign, row in zip(self.signs, self.rows)]
        return np.sum(drives, axis=0)


def route_traction_pair(group_a: str, modal_a, group_b: str,
                        modal_b) -> tuple[RoutedTraction, ...]:
    """Route A/-F and B/+F, subtracting both rows inside one group."""
    first, second = _map(modal_a), _map(modal_b)
    if group_a == group_b:
        if first.shape[0] != second.shape[0]:
            raise GroupObjectError("Same-group traction mode counts differ")
        return (RoutedTraction(group_a, (first, second), (-1.0, 1.0)),)
    return (
        RoutedTraction(group_a, (first,), (-1.0,)),
        RoutedTraction(group_b, (second,), (1.0,)),
    )


def _group_of(group_of_object, ref: str) -> str:
    group = group_of_object.get(object_of(ref))
    if group is None:
        raise GroupObjectError(
            f"Strike port {ref!r} names no group member"
        )
    return group


def route_traction_record(record, group_of_object,
                          compiled: dict[str, CompiledAssembly],
                          event: int = 0) -> tuple[RoutedTraction, ...]:
    """Route one strike using assembled port_vectors, preserving reaction."""
    try:
        contact = strike_record(record)
        group_a = _group_of(group_of_object, contact.port_a)
        group_b = _group_of(group_of_object, contact.port_b)
        modal_a = assembly_traction_map(
            compiled[group_a], contact.port_a)
        modal_b = assembly_traction_map(
            compiled[group_b], contact.port_b)
        frame_a = assembly_traction_frame(compiled[group_a], contact.port_a)
        frame_b = assembly_traction_frame(compiled[group_b], contact.port_b)
        modal_b = modal_b @ frame_a
        routed = route_traction_pair(group_a, modal_a, group_b, modal_b)
        return tuple(replace(item, event=event) for item in routed)
    except (AssemblySpecError, ValueError) as error:
        raise GroupObjectError(str(error)) from error
