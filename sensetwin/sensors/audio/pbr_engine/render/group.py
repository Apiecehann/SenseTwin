"""Group pressure: one native call per group, direct radiation once.

A group plan holds one contact set per entry. This module turns each set into
the pressure its modes radiate. Every group gets exactly one native kernel
call: its assembled bank drives the first slot and an empty bank the second,
so the C ABI and its pulse solver stay as they are. The pickups are the rows
the plan routed to that group, zero for an event another group owns, so a
cross-group strike still sums coherently at the receiver.

Direct radiation is a fact about a contact, not about the group carrying it:
the volume, dipole and patch terms run once over the plan's events, not once
per group. A group whose bank has no audio-band mode still carries contacts,
and those contacts radiate directly.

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

from dataclasses import replace

import numpy as np

from ..physics.bank import ModalBank
from ..physics.group import CompiledGroup, CompiledGroupPlan
from ..physics.group.components import object_of
from ..physics.group.drive import bounded_pickups
from ..physics.impact import CompiledImpactPlan
from .assembly import group_plan, impact_plan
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
                 seating, pickups=None) -> tuple:
    """One group's modal pressure from exactly one native kernel call."""
    bank = replace(group.compiled.bank,
                   per_event_pickup_gains=(
                       group.pickups if pickups is None else pickups))
    plan = CompiledImpactPlan(
        bank,
        empty_bank(len(impact.contacts)),
        impact.contacts,
        impact.acoustic_transit_s,
        impact.resolved_contact,
    )
    return renderer._principled_native(plan, n_samples, seating)


def render_group_plan(renderer, plan: CompiledGroupPlan, impact,
                      n_samples: int, *, seed: int, seating=None,
                      direct: bool = True, gain: bool = True) -> tuple:
    """Sum one native call per group, then radiate each contact once.

    ``gain=False`` returns the pre-microphone pressure as float64, which is
    the form the rigid stages assemble before their own final scaling.
    """
    n = int(n_samples)
    audio, pulses, derivatives = _modal_pressure(
        renderer, plan, impact, n, seating)
    if direct:
        _radiate_once(renderer, plan, impact, audio, pulses, derivatives,
                      seed)
    if not gain:
        return audio, _meta(plan)
    return (GLOBAL_MIC_GAIN * audio).astype(np.float32), _meta(plan)


def _modal_pressure(renderer, plan, impact, n: int, seating):
    """Every group's modal pressure, exactly one native call each."""
    audio = np.zeros(n)
    pulses = derivatives = None
    if not plan.events:
        return audio, pulses, derivatives
    _check_contacts(plan, impact)
    seating = _seating(seating, n)
    pickups = _bounded(plan, impact)
    for group in plan.groups:
        group_audio, _, _, group_pulses, group_derivs = render_group(
            renderer, group, impact, n, seating, pickups.get(group.group.id))
        audio += group_audio
        pulses, derivatives = group_pulses, group_derivs
    return audio, pulses, derivatives


def _bounded(plan, impact) -> dict:
    """The plan's driven pickups under the per-group passivity bound."""
    pickups = {item.group.id: item.pickups for item in plan.groups}
    scales = _drive_scales(plan, impact)
    driven = {
        name: rows * scales[name][:, None]
        for name, rows in pickups.items()
    }
    return bounded_pickups(
        driven,
        {item.group.id: item.compiled.bank.mass_kg for item in plan.groups},
        impact.contacts,
    )


def _drive_scales(plan, impact) -> dict:
    """Apply each contact's law scale once to every group it drives."""
    scales = {
        item.group.id: np.ones(len(impact.contacts))
        for item in plan.groups
    }
    for strike in plan.routed:
        if strike.group in scales:
            scales[strike.group][strike.event] = (
                impact.contacts[strike.event].drive_scale
            )
    return scales


class GroupRenderMixin:
    """Mechanism entry point for ``group_impact`` observations."""

    def _render_group_impact(self, obs, *, direct: bool = True):
        if obs.group_objects:
            from .group_timeline import render_group_timeline
            return render_group_timeline(self, obs, direct=direct)
        if obs.group_holds or obs.group_loads or obs.group_preloads:
            raise ValueError(
                "group fields require non-empty group_objects"
            )
        events = _renderable(obs)
        plan = group_plan(obs, events)
        impact = impact_plan(self, obs, events)
        pcm, meta = render_group_plan(
            self, plan, impact, obs.n_samples, seed=obs.seed, direct=direct,
            gain=False,
        )
        pcm, budget = self._finalize_pressure(pcm, obs)
        return pcm, {**meta, **budget, "mechanism": obs.mechanism_kind}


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
    """Every carried contact's direct terms, regardless of modal silence."""
    rows = list(_carried_events(plan))
    if not rows or pulses is None:
        return
    radiation = CompiledImpactPlan(
        empty_bank(),
        empty_bank(),
        tuple(impact.contacts[index] for index in rows),
        impact.acoustic_transit_s,
        impact.resolved_contact,
        0.0,
        _work(impact, rows),
        _receiver_banks(plan, impact, tuple(rows)),
    )
    renderer._radiate_contacts(audio, radiation, pulses[rows],
                               derivatives[rows], seed)


def _receiver_banks(plan, impact, rows) -> tuple:
    """Each event's measured-load tail lands on its ported face's group."""
    if not any(impact.contacts[index].measured_load for index in rows):
        return ()
    banks = []
    for index in rows:
        item = _owner(plan, plan.events[index])
        banks.append(replace(
            item.compiled.bank,
            per_event_pickup_gains=item.pickups[list(rows)],
        ))
    return tuple(banks)


def _owner(plan, record):
    """The compiled group that owns a record's ported face."""
    ref = record.port_b
    if not ref:
        raise ValueError(
            "A measured-load tail needs the ported face's port, and the "
            "record names none"
        )
    owner = object_of(ref)
    return _find_owner(plan, owner, ref)


def _find_owner(plan, owner: str, ref: str):
    for item in plan.groups:
        if owner in [member.id for member in item.group.members]:
            return item
    raise ValueError(
        f"The ported face {ref!r} belongs to no compiled group"
    )


def _carried_events(plan) -> tuple[int, ...]:
    """Events routed to groups in this plan, including modeless groups."""
    groups = {item.group.id for item in plan.groups}
    return tuple(sorted({
        strike.event for strike in plan.routed if strike.group in groups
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


