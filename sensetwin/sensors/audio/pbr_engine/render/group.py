"""Group pressure: shared pulses, additive banks, direct radiation once.

A group plan holds one contact set per entry. This module prepares one shared
pulse table through the double-empty-bank export, then adds each compiled
group's bank in plan order. Pickups are the rows routed to that group, zero for
an event another group owns, so a cross-group strike still sums coherently.

Direct radiation is a fact about a contact, not about the group carrying it:
the volume, dipole and patch terms run once over the plan's events, not once
per group. A group whose bank has no audio-band mode still carries contacts,
and those contacts radiate directly.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..physics.bank import ModalBank
from ..physics.group import CompiledGroupPlan
from ..physics.group.drive import bounded_pickups
from ..physics.impact import CompiledImpactPlan
from .assembly import group_plan, impact_plan
from .constants import GLOBAL_MIC_GAIN
from .rigid.batch import pulse_bank_job, run
from .rigid.pulse import _bank_readout_gains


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


def render_group_plan(renderer, plan: CompiledGroupPlan, impact,
                      n_samples: int, *, seed: int, seating=None,
                      direct: bool = True, gain: bool = True) -> tuple:
    """Prepare pulses once, add each group's bank, then radiate contacts once.

    ``gain=False`` returns the pre-microphone pressure as float64, which is
    the form the rigid stages assemble before their own final scaling.
    """
    n = int(n_samples)
    from .rigid.enclosure import prescribed_enclosure
    from .group_prepared import prepare_group_render

    if direct and prescribed_enclosure(impact):
        prepared = prepare_group_render(
            renderer, plan, impact, n, seed=seed, seating=seating)
        audio, _ = prepared.render_raw(renderer)
    else:
        audio, pulses, derivatives = _modal_pressure(
            renderer, plan, impact, n, seating)
        if direct:
            _radiate_once(renderer, plan, impact, audio, pulses,
                          derivatives, seed)
    return _readout(audio, gain), _meta(plan)


def _readout(audio, gain):
    return (GLOBAL_MIC_GAIN * audio).astype(np.float32) if gain else audio


def _modal_pressure(renderer, plan, impact, n: int, seating):
    """One shared pulse preparation followed by one additive call per group."""
    audio = np.zeros(n)
    if not plan.events:
        return audio, None, None
    _check_contacts(plan, impact)
    seating = _seating(seating, n)
    pickups = _bounded(plan, impact)
    rows, pulses, derivatives = renderer._prepare_principled_pulses(
        impact, n, seating)
    banks = tuple(replace(
        group.compiled.bank,
        per_event_pickup_gains=pickups[group.group.id])
        for group in plan.groups)
    render_banks(renderer, banks, rows, pulses, n, seating, audio)
    return audio, pulses, derivatives


def render_banks(renderer, banks, rows, pulses, n, seating, audio):
    """Submit one additive pulse-bank batch in compiled group order."""
    jobs = []
    for bank in banks:
        real, imag, stride = _bank_readout_gains(bank, n)
        jobs.append(pulse_bank_job(
            bank, real, imag, stride, rows, seating, pulses, np.zeros(n), n))
    run(renderer, jobs, "Principled additive bank failed")
    for job in jobs:
        audio += job._audio_output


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
    internal = (s for s in plan.routed
                if impact.contacts[s.event].measured_load is None)
    for strike in internal:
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
        plan, impact = authored_group_plan(self, obs)
        pcm, meta = render_group_plan(
            self, plan, impact, obs.n_samples, seed=obs.seed, direct=direct,
            gain=False,
        )
        pcm, budget = self._finalize_pressure(pcm, obs)
        return pcm, {**meta, **budget, "mechanism": obs.mechanism_kind}


def authored_group_plan(renderer, obs) -> tuple:
    """Compile the non-timeline authored group and its contact laws."""
    events = _renderable(obs)
    return group_plan(obs, events), impact_plan(renderer, obs, events)


def _renderable(obs) -> tuple:
    """The observation's strikes a clip of this length can drive."""
    return tuple(
        event for event in obs.events
        if 0.0 <= event.time_s < obs.duration_s
        and (event.measured_load is not None or event.energy_j != 0)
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
    radiation, rows = _radiation_plan(plan, impact)
    if not rows or pulses is None:
        return
    indices = list(rows)
    renderer._radiate_contacts(audio, radiation, pulses[indices],
                               derivatives[indices], seed)


def _radiation_plan(plan, impact) -> tuple[CompiledImpactPlan, tuple]:
    """Select the contacts carried by this group."""
    rows = tuple(_carried_events(plan))
    radiation = CompiledImpactPlan(
        empty_bank(),
        empty_bank(),
        tuple(impact.contacts[index] for index in rows),
        impact.acoustic_transit_s,
        impact.resolved_contact,
        0.0,
        _work(impact, rows),
    )
    return radiation, rows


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


