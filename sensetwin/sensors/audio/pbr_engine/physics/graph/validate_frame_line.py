"""Validation for the kinematic three-channel plate/frame interface."""
from __future__ import annotations

from .spec import AssemblySpec, AssemblySpecError, JunctionSpec


def validate_frame_line_junction(junction: JunctionSpec,
                                 refs: dict[str, str]) -> None:
    """A frame line is a two-ended kinematic glue, never a scalar contact."""
    kinds = [refs[ref] for ref in junction.ports]
    if "frame_line" not in kinds:
        return
    if junction.kind != "glue" or len(kinds) != 2 or any(
            kind != "frame_line" for kind in kinds):
        raise AssemblySpecError(
            f"junction {junction.id!r}: frame_line needs a two-port glue"
        )


def validate_frame_line_sets(spec: AssemblySpec,
                             refs: dict[str, str]) -> None:
    """The runtime contact and support sets remain scalar."""
    for name, ports in (("contact", spec.contact_ports),
                        ("support", spec.support_ports)):
        if any(refs[ref] == "frame_line" for ref in ports):
            raise AssemblySpecError(
                f"A frame_line cannot be an assembly {name} port"
            )
