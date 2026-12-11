"""Group-plan diagnostics for measured and automatic statics."""
from __future__ import annotations

from dataclasses import dataclass
import math

from .components import shared_members


@dataclass(frozen=True)
class GroupDiagnostics:
    """What the plan did, in counts and named decisions."""

    n_groups: int
    n_contacts: int
    n_events: int
    shared_members: tuple[str, ...]
    sliding_groups: tuple[str, ...]
    measured_groups: tuple[str, ...] = ()
    unexplained_load_groups: tuple[str, ...] = ()
    max_force_residual_n: float = 0.0
    max_moment_residual_nm: float = 0.0
    auto_measured_groups: tuple[str, ...] = ()
    unevaluated_statics_groups: tuple[str, ...] = ()


def group_diagnostics(groups, parts, n_events: int,
                      auto_measured: bool) -> GroupDiagnostics:
    """Summarize only evaluated measured residuals."""
    measured = tuple(group for group in groups
                     if group.statics is not None and group.statics.measured)
    evaluated = tuple(group for group in measured
                      if group.statics.residual_evaluated)
    automatic = tuple(group.id for group in measured) if auto_measured else ()
    return GroupDiagnostics(
        n_groups=len(groups),
        n_contacts=sum(len(group.contacts) for group in groups),
        n_events=n_events,
        shared_members=shared_members(parts),
        sliding_groups=tuple(group.id for group in groups if group.sliding),
        measured_groups=tuple(group.id for group in measured),
        unexplained_load_groups=tuple(
            group.id for group in evaluated if _unexplained(group)
        ),
        max_force_residual_n=max(
            (_norm(group.statics.force_residual_n) for group in evaluated),
            default=0.0,
        ),
        max_moment_residual_nm=max(
            (_norm(group.statics.moment_residual_nm) for group in evaluated),
            default=0.0,
        ),
        auto_measured_groups=automatic,
        unevaluated_statics_groups=tuple(
            group.id for group in measured
            if not group.statics.residual_evaluated
        ),
    )


def _unexplained(group):
    solution = group.statics
    force_limit = 1.0e-6 * max(solution.total_load_n, 1.0)
    moment_limit = force_limit * max(
        1.0, max((math.hypot(*contact.position_m[:2])
                  for contact in group.contacts), default=0.0))
    return (_norm(solution.force_residual_n) > force_limit
            or _norm(solution.moment_residual_nm) > moment_limit)


def _norm(value):
    return math.sqrt(sum(item * item for item in value))
