"""Resolve a contact record to the port row it drives and its drive sign.

A contact names a port and states which way it pushes the ported body. The
port row is a scalar drive, so the face the port sits on only enters through
that comparison: a contact along the port's outward normal pulls, and one
against it presses. Both are drivable; a contact that is not normal to the
declared face is not, because a face port has no tangential channel.

The row lookup is the same one the assembly renderer uses, so a record and a
hand-written port reference cannot disagree about which row they mean.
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


def _drive_sign(normal, port: PortSpec) -> float:
    """How a contact along ``normal`` drives the port's outward normal."""
    alignment = sum(
        float(a) * float(b) for a, b in zip(normal, port.normal)
    )
    if abs(abs(alignment) - 1.0) > NORMAL_TOLERANCE:
        raise AssemblySpecError(
            f"Contact on port {port.id!r} is not normal to its face: "
            f"contact {tuple(normal)} against face {port.normal}"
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
