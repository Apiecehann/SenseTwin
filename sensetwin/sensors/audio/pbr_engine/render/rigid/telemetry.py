"""Render a telemetry contact pair through its contact groups.

The calibrated families render as contact groups: one native call per group,
an empty second bank, and the once-per-clip direct radiation. A group is a
connected component, so the receiver and the bench it rests on render as one
group and the bench appears once; the striker is its own group because no
sustained contact joins it.

Three things keep the two-body plan, and each says why in the render
metadata rather than falling back silently: the open vessel (its scene
cannot bind another object yet), the rail slab whose fixture is not measured
(so it states no baseplate or bench), and the two bank-level calibrations
that act on both banks at once (a captive pawl and a ridged scrape). A pair
whose events merged onto one sample also stays two-body, because the group
plan aligns one record per compiled contact.
"""
from __future__ import annotations

import numpy as np

from ...material.si.catalog import resolve_si_material

from ...physics.group import compile_group_plan
from ...physics.group.telemetry import bind_groups
from ..group import render_group_plan


def render_groups(renderer, state) -> str | None:
    """Render the events as contact groups, or name why the plan stays."""
    reason = _legacy_reason(state)
    if reason is not None:
        return reason
    return _bind_and_render(renderer, state)


def _bind_and_render(renderer, state) -> str | None:
    binding = _binding(state)
    if not binding.available:
        return "+".join(binding.legacy)
    if not binding.holds:
        return "no_sustained_contact"
    _render(renderer, state, binding)
    return None


def _render(renderer, state, binding) -> None:
    """Compile the groups and render them into the stage's audio."""
    plan = compile_group_plan(
        binding.objects, binding.holds, binding.records,
        validate_geometry=False,
    )
    decay = renderer._seating_decay(state.obs, state.plan.contacts,
                                    state.a, state.b)
    state.audio, state.group_meta = render_group_plan(
        renderer, plan, state.plan, state.n, seed=state.seed,
        seating=decay, gain=False)
    state.groups = plan


def _binding(state):
    return bind_groups(
        state.a, state.b, state.table, state.events,
        mat_a=state.mat_a, mat_b=state.mat_b,
        table_material=_table_material(state.table),
        contact_radius_m=state.obs.reduced_contact_radius_m,
        duration_s=state.obs.duration_s,
    )


def _legacy_reason(state) -> str | None:
    if not state.events:
        return "no_events"
    if _support_metered(state.obs):
        return "support_metered"
    return _bank_calibration(state.obs) or _plan_misalignment(state)


def _support_metered(obs) -> bool:
    """A clip that meters support: the body seats and lifts within it.

    The two-bank plan states that lift-off as two banks with a per-event
    row mask, which a single compiled group cannot express.
    """
    n = obs.n_samples
    load = np.asarray(obs.load_n_48k)
    power = np.asarray(obs.power_w_48k)
    return bool((load.shape == (n,) and np.any(load > 0.0))
                or (power.shape == (n,) and np.any(power > 0.0)))


def _bank_calibration(obs):
    """The calibrations that act on both banks at once."""
    if obs.slide_submode == "ridged_scrape":
        return "ridged_scrape"
    if obs.joint_submode == "tape_measure":
        return "tape_measure"
    return None


def _plan_misalignment(state):
    if any(event.a_on_support for event in state.events):
        return "seated_striker"
    if len(state.plan.contacts) != len(state.events):
        return "merged_events"
    return None


def _table_material(table):
    if table is None:
        return None
    return table.material_prior or resolve_si_material(table.material)


