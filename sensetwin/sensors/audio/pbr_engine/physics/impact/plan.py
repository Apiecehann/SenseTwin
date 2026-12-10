"""Two body impact plan coordinator."""
from __future__ import annotations

from collections.abc import Sequence

from .stages import (
    _stage_contact_fields,
    _stage_event_kinematics,
    _stage_modal_banks,
)
from .events import _stage_event_banks
from .fields import ImpactEvent
from .assembly import _stage_plan_assembly

from dataclasses import dataclass
from typing import Any


@dataclass
class ImpactPlanState:
    """Contact, event and bank fields for one impact plan."""

    mat_a: Any
    mat_b: Any
    geom_a: Any
    geom_b: Any
    events: Any
    support_table: Any
    contact_kd: Any
    pair_contact_radius_m: Any
    resolved_geometry: Any
    pair_damping_scale: Any


def compile_two_body_impact_plan(mat_a, mat_b, geom_a, geom_b, events: Sequence[ImpactEvent],
                                 support_table=None, contact_kd=None, *, pair_contact_radius_m=None, resolved_geometry=False,
                                 pair_damping_scale=None):
    state = ImpactPlanState(
        mat_a=mat_a, mat_b=mat_b, geom_a=geom_a, geom_b=geom_b,
        events=events, support_table=support_table, contact_kd=contact_kd,
        pair_contact_radius_m=pair_contact_radius_m,
        resolved_geometry=resolved_geometry,
        pair_damping_scale=pair_damping_scale,
    )
    state.scale_bank_pickups = True
    _stage_contact_fields(state)
    _stage_event_kinematics(state)
    _stage_modal_banks(state)

    # Pre-resolve per-event effective mass, impact speed, energy, and impulse for passivity bounds.
    _stage_event_banks(state)
    return _stage_plan_assembly(state)
