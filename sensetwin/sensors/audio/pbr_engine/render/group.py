"""Group pressure: one native call per group, direct radiation once.

A group plan holds one contact set per entry. This module turns each set into
the pressure its modes radiate. Every group gets exactly one native kernel
call: its assembled bank drives the first slot and an empty bank the second,
so the C ABI and its pulse solver stay as they are. The pickups are the rows
the plan routed to that group, zero for an event another group owns, so a
cross-group strike still sums coherently at the receiver.

Direct radiation is a fact about a contact, not about the group carrying it:
the volume, dipole and patch terms run once over the plan's events, not once
per group. A group whose bank has no audio-band mode irradiates nothing, so a
contact that only silent groups carry adds no direct pressure either.

The authored observation path is the degenerate single-group case: one spec,
one member, one group. Its event drives come from the assembly's own port
rows, because a single object names only the face it was struck on. That path
states its pressure as modes alone, which is the convention it had before the
group renderer existed; the group path is the one that adds the direct terms,
and the entry that renders both alike is the one that retires the two-bank
skeleton.

A measure with no port identity is not a contact: the legacy single-ended
path reads it, and the group path refuses it instead of inventing the far end.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from ..material.si.catalog import resolve_si_material
from ..physics.bank import ModalBank
from ..physics.graph.cache import compile_assembly
from ..physics.graph.port_signal import contact_row
from ..physics.group import (
    CompiledGroup,
    CompiledGroupPlan,
    Group,
    GroupDiagnostics,
    GroupObject,
    RoutedStrike,
)
from ..physics.impact import (
    CompiledImpactPlan,
    ImpactEvent,
    compile_two_body_impact_plan,
)
from .constants import GLOBAL_MIC_GAIN


def empty_bank(n_events: int = 0) -> ModalBank:
    """A body with no mode, stating one empty pickup row per event."""
    return ModalBank(
        np.zeros(0),
        np.zeros(0),
        np.zeros(0),
        np.zeros(0, dtype=complex),
        np.zeros((int(n_events), 0)),
        (),
        np.zeros(0),
    )


def render_group(renderer, group: CompiledGroup, impact, n_samples: int,
                 seating) -> tuple:
    """One group's modal pressure from exactly one native kernel call."""
    bank = replace(group.compiled.bank,
                   per_event_pickup_gains=group.pickups)
    plan = CompiledImpactPlan(
        bank,
        empty_bank(len(impact.contacts)),
        impact.contacts,
        impact.acoustic_transit_s,
        impact.resolved_contact,
    )
    return renderer._principled_native(plan, n_samples, seating)


def render_group_plan(renderer, plan: CompiledGroupPlan, impact,
                      n_samples: int, *, seed: int,
                      seating=None, direct: bool = True) -> tuple:
    """Sum one native call per group, then radiate each contact once."""
    n = int(n_samples)
    audio, pulses, derivatives = _modal_pressure(
        renderer, plan, impact, n, seating)
    if direct:
        _radiate_once(renderer, plan, impact, audio, pulses, derivatives,
                      seed)
    return (GLOBAL_MIC_GAIN * audio).astype(np.float32), _meta(plan)


def _modal_pressure(renderer, plan, impact, n: int, seating):
    """Every group's modal pressure, exactly one native call each."""
    audio = np.zeros(n)
    pulses = derivatives = None
    if not plan.events:
        return audio, pulses, derivatives
    _check_contacts(plan, impact)
    seating = _seating(seating, n)
    for group in plan.groups:
        group_audio, _, _, group_pulses, group_derivs = render_group(
            renderer, group, impact, n, seating)
        audio += group_audio
        pulses, derivatives = group_pulses, group_derivs
    return audio, pulses, derivatives


def group_plan(obs, events) -> CompiledGroupPlan:
    """The single group an authored assembly-spec observation states."""
    spec = obs.assembly_spec
    if spec is None:
        raise ValueError("group_impact requires an assembly_spec")
    compiled = compile_assembly(spec)
    member = GroupObject(spec.name or "body", spec, obs.mass_kg)
    records = tuple(_contact(event) for event in events)
    pickups, routed = _drives(compiled, member.id, records)
    group = Group(member.id, (member,))
    return CompiledGroupPlan(
        (CompiledGroup(group, compiled, pickups),),
        records,
        routed,
        GroupDiagnostics(1, 0, len(records), (), ()),
    )


def impact_plan(renderer, obs, events) -> CompiledImpactPlan:
    """The per-event contact law of an authored observation's strikes."""
    a, b, _ = renderer._contact_geometry(obs)
    mat_a = a.material_prior or resolve_si_material(a.material)
    mat_b = b.material_prior or resolve_si_material(b.material)
    impacts = [_impact_event(event, obs.mass_kg) for event in events]
    return compile_two_body_impact_plan(
        mat_a,
        mat_b,
        a,
        b,
        impacts,
        contact_kd=obs.contact_kd,
        pair_contact_radius_m=obs.reduced_contact_radius_m,
        pair_damping_scale=obs.source_damping_scale,
    )


class GroupRenderMixin:
    """Mechanism entry point for ``group_impact`` observations."""

    def _render_group_impact(self, obs, *, direct: bool = True):
        events = _renderable(obs)
        plan = group_plan(obs, events)
        impact = impact_plan(self, obs, events)
        pcm, meta = render_group_plan(
            self, plan, impact, obs.n_samples, seed=obs.seed, direct=direct,
        )
        return pcm, {**meta, "mechanism": obs.mechanism_kind}


def _renderable(obs) -> tuple:
    """The observation's strikes a clip of this length can drive."""
    return tuple(
        event for event in obs.events
        if 0.0 <= event.time_s < obs.duration_s and event.energy_j != 0
    )


def _check_contacts(plan, impact) -> None:
    """A group call needs one compiled contact per event, in event order."""
    if len(impact.contacts) != len(plan.events):
        raise ValueError(
            "A group plan needs one compiled contact per event"
        )


def _seating(seating, n: int) -> np.ndarray:
    if seating is None:
        return np.ones(n)
    values = np.asarray(seating, dtype=float)
    if values.shape != (n,):
        raise ValueError("seating_decay must be sample-aligned")
    return values


def _radiate_once(renderer, plan, impact, audio, pulses, derivatives,
                  seed) -> None:
    """The direct terms of every audible group's contacts, one pass."""
    carried = _audible_events(plan)
    if not carried or pulses is None:
        return
    rows = list(carried)
    radiation = CompiledImpactPlan(
        empty_bank(),
        empty_bank(),
        tuple(impact.contacts[index] for index in rows),
        impact.acoustic_transit_s,
        impact.resolved_contact,
        0.0,
        _work(impact, rows),
    )
    renderer._radiate_contacts(audio, radiation, pulses[rows],
                               derivatives[rows], seed)


def _audible_events(plan) -> tuple[int, ...]:
    """Events a group with an audio-band mode carries, in event order."""
    audible = {
        group.group.id for group in plan.groups
        if group.compiled.bank.frequency_hz.size > 0
    }
    return tuple(sorted({
        strike.event for strike in plan.routed
        if strike.group in audible
    }))


def _work(impact, carried) -> tuple[float, ...]:
    if not impact.enclosure_work_j:
        return ()
    return tuple(impact.enclosure_work_j[index] for index in carried)


def _meta(plan) -> dict:
    groups = plan.groups
    meta = {
        "active": True,
        "groups": len(groups),
        "modes": int(sum(group.compiled.bank.frequency_hz.size
                         for group in groups)),
        "events": len(plan.events),
    }
    if len(groups) == 1:
        meta["assembly_rank"] = groups[0].compiled.diagnostics.rank
    return meta


def _contact(event) -> object:
    if event.contact is None:
        raise ValueError("Every group event needs a contact record")
    return event.contact


def _drives(compiled, group_id: str, records) -> tuple:
    """The rows each event drives and the group's per-event pickups."""
    pickups = np.zeros((len(records), compiled.bank.frequency_hz.size))
    routed = []
    for index, record in enumerate(records):
        row, sign = contact_row(compiled, record)
        pickups[index] = sign * compiled.bank.per_event_pickup_gains[row]
        routed.append(
            RoutedStrike(index, group_id, ((row, sign),))
        )
    return pickups, tuple(routed)


def _impact_event(event, mass_kg: float) -> ImpactEvent:
    speed = event.v_impact_m_s or 0.0
    if speed <= 0.0 and event.energy_j > 0.0:
        speed = _approach_speed(event.energy_j, mass_kg)
    return ImpactEvent(
        event.time_s,
        speed,
        (event.rel_dx_m, event.rel_dy_m, event.rel_dz_m),
        event.energy_j,
        contact_kd=event.contact_kd,
        measured_load=event.measured_load,
        load_intervals=event.load_intervals,
    )


def _approach_speed(energy_j, mass_kg: float) -> float:
    if energy_j <= 0.0 or mass_kg <= 0.0:
        return 0.0
    return math.sqrt(2.0 * energy_j / mass_kg)
