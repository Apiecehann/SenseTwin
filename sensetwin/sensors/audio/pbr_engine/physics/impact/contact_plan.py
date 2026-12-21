"""Compile contact laws against caller-supplied modal banks."""
from __future__ import annotations

from collections.abc import Sequence

from .events import _stage_event_banks
from .fields import ImpactEvent
from .plan import ImpactPlanState
from .stages import (
    _stage_contact_fields,
    _stage_event_kinematics,
)


def compile_contact_plan(mat_a, mat_b, geom_a, geom_b, bank_a, bank_b,
                         events: Sequence[ImpactEvent], support_table=None,
                         contact_kd=None, *, pair_contact_radius_m=None,
                         resolved_geometry=False, pair_damping_scale=None,
                         scale_bank_pickups=True, shared_motion=False):
    """Compile events without rebuilding either body's modal bank.

    ``scale_bank_pickups=False`` leaves the supplied pickups read-only and
    reports plastic recoil through each contact's ``drive_scale`` instead.
    Shared group ports need a joint projection, so retain their group's
    receptance model instead of summing independent endpoint mobilities.
    """
    state = ImpactPlanState(
        mat_a=mat_a, mat_b=mat_b, geom_a=geom_a, geom_b=geom_b,
        events=events, support_table=support_table, contact_kd=contact_kd,
        pair_contact_radius_m=pair_contact_radius_m,
        resolved_geometry=resolved_geometry,
        pair_damping_scale=pair_damping_scale,
        shared_motion=shared_motion,
    )
    state.scale_bank_pickups = bool(scale_bank_pickups)
    _stage_contact_fields(state)
    _stage_event_kinematics(state)
    state.banks = [bank_a, bank_b]
    _stage_event_banks(state)
    from .assembly import _stage_plan_assembly
    return _stage_plan_assembly(state)
