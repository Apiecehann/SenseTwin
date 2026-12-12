"""Resolve a contact record to the port row it drives and its drive sign.

A contact names a port and states which way it pushes the ported body. The
port row is a scalar drive, so the face the port sits on only enters through
that comparison: a contact along the port's outward normal pulls, and one
against it presses. Both are drivable; a contact that is not normal to the
declared face is not, because a face port has no tangential channel.

A contact whose two faces are in one assembly is a relative drive: both
rows apply, the ported face with its sign and the reaction face with the
opposite one. The row lookup is the same one the assembly renderer uses, so
a record and a hand-written port reference cannot disagree about which row
they mean.
"""
from __future__ import annotations

import math

from ...core.contact_record import ContactRecord
from .assemble import CompiledAssembly
from .spec import AssemblySpecError, PortSpec

NORMAL_TOLERANCE = 1.0e-6


def _by_ref(compiled: CompiledAssembly) -> dict[str, PortSpec]:
    """Every element port of a compiled spec, by its full reference."""
    return {
        f"{element.id}.{port.id}": port
        for element in compiled.spec.elements
        for port in element.ports
    }


def _port(compiled: CompiledAssembly, ref: str) -> PortSpec:
    """The element port a contact port reference names."""
    port = _by_ref(compiled).get(ref)
    if port is None:
        raise AssemblySpecError(f"Unknown assembly contact port {ref!r}")
    return port


def _drive_sign(normal, port: PortSpec, validate: bool = True) -> float:
    """How a contact along ``normal`` drives the port's outward normal."""
    from .pose import port_group_normal

    face_normal = port_group_normal(port)
    alignment = sum(
        float(a) * float(b) for a, b in zip(normal, face_normal)
    )
    if validate and abs(abs(alignment) - 1.0) > NORMAL_TOLERANCE:
        raise AssemblySpecError(
            f"Contact on port {port.id!r} is not normal to its face: "
            f"contact {tuple(normal)} against face {face_normal}"
        )
    return -math.copysign(1.0, alignment)


def contact_row(compiled: CompiledAssembly,
                record: ContactRecord) -> tuple[int, float]:
    """The bank row and the signed drive one contact record applies."""
    row = compiled.port_rows.get(record.port_b)
    if row is None:
        raise AssemblySpecError(
            f"Unknown assembly contact port {record.port_b!r}"
        )
    if record.normal is None:
        raise AssemblySpecError(
            f"Contact on port {record.port_b!r} states no direction"
        )
    return row, _drive_sign(record.normal, _port(compiled, record.port_b))


def drive_row(compiled: CompiledAssembly, record: ContactRecord,
              ref: str, validate_normal: bool = True) -> tuple[int, float]:
    """One face of a contact: its bank row and its signed drive.

    A contact presses the ported body (``port_b``) and its reaction presses
    the other face (``port_a``), so the ported face keeps the sign its
    normal gives and the reaction face takes the opposite one. Both faces
    then add up to the relative drive a contact inside one assembly applies.
    """
    _require_direction(record, ref)
    row = _drive_row_ref(compiled, ref)
    sign = _drive_sign(record.normal, _port(compiled, ref), validate_normal)
    return row, sign if ref == record.port_b else -sign


def _require_direction(record, ref: str) -> None:
    if record.normal is None:
        raise AssemblySpecError(f"Contact on {ref!r} states no direction")


def _drive_row_ref(compiled: CompiledAssembly, ref: str) -> int:
    row = compiled.port_rows.get(ref)
    if row is None:
        raise AssemblySpecError(f"Unknown assembly contact port {ref!r}")
    return row


def pair_rows(compiled: CompiledAssembly, record: ContactRecord,
              validate_normal: bool = True) -> tuple[tuple[int, float], ...]:
    """The two drives an internal contact applies to one assembly.

    The pair is the reaction of the two rows: the ported face's drive plus
    the opposite face's drive. Driving one side alone would drop the
    reaction and load the group with a one-sided force.
    """
    if not record.port_a or not record.port_b:
        raise AssemblySpecError(
            "An internal contact needs both of its ports"
        )
    return (
        drive_row(compiled, record, record.port_a, validate_normal),
        drive_row(compiled, record, record.port_b, validate_normal),
    )
