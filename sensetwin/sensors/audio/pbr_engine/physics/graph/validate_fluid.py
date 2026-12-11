"""Fluid-junction validation, including coordinate-specific damping units."""
from __future__ import annotations

import math

from .spec import AssemblySpecError, JunctionSpec
from .validate_common import is_positive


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
    if not math.isfinite(float(value)) or float(value) < 0.0:
        raise AssemblySpecError(
            f"junction {junction.id!r}: fluid {label} must be finite "
            "and non-negative"
        )


def _check_fluid_damping(junction: JunctionSpec) -> None:
    _check_optional_nonnegative(junction, "damping_ns_m", "damping")
    _check_optional_nonnegative(
        junction, "fluid_damping_pa_s_m3", "volume damping")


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


def _check_fluid_coordinate_damping(junction: JunctionSpec,
                                    refs: dict[str, str]) -> None:
    volume = any(refs[ref] == "volume" for ref in junction.ports)
    if volume and junction.damping_ns_m is not None:
        raise AssemblySpecError(
            f"junction {junction.id!r}: volume ports require "
            "fluid_damping_pa_s_m3")
    if not volume and junction.fluid_damping_pa_s_m3 is not None:
        raise AssemblySpecError(
            f"junction {junction.id!r}: volume damping needs a volume port")


def validate_fluid(junction: JunctionSpec, refs: dict[str, str]) -> None:
    """Validate one fluid junction against its port coordinate units."""
    _check_fluid_volume(junction)
    _check_fluid_damping(junction)
    _check_fluid_inertance(junction)
    _check_fluid_signs(junction)
    _check_fluid_ports(junction, refs)
    _check_fluid_coordinate_damping(junction, refs)
