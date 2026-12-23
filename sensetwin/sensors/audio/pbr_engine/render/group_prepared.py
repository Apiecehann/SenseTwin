"""Per-observation prepared authored group and timeline source plans."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..physics.group.contact_law import compile_group_contact_law
from .prepared import readonly, readonly_bank


@dataclass(frozen=True)
class PreparedGroupRender:
    """Shared pulses and banks; None seating means explicit unit decay."""

    plan: object
    impact: object
    n: int
    seed: int
    direct: bool
    banks: tuple
    rows: np.ndarray | None
    pulses: np.ndarray | None
    derivatives: np.ndarray | None
    seating: np.ndarray | None
    radiation: tuple
    meta: dict
    forced: bool = False
    direct_transient: object | None = None
    joint_drives: tuple = ()

    def render_raw(self, renderer) -> tuple[np.ndarray, dict]:
        """Render pre-microphone pressure without public finalization."""
        audio = np.zeros(self.n)
        return audio, self.render_raw_into(renderer, audio)

    def render_raw_into(self, renderer, audio) -> dict:
        """Add local impact windows to one caller-owned final channel."""
        _render_banks_into(renderer, self, audio)
        _render_radiation(renderer, self, audio)
        return dict(self.meta)


def _render_banks_into(renderer, prepared, audio):
    if not prepared.banks:
        return
    unit = _unit_seating(prepared)
    if prepared.forced:
        _render_forced_banks_into(renderer, prepared, audio, unit)
        return
    _render_pulse_banks_into(renderer, prepared, audio, unit)


def _render_pulse_banks_into(renderer, prepared, audio, unit):
    from .rigid.prepared_render import render_banks

    render_banks(renderer, prepared, audio, prepared.banks)


def _unit_seating(prepared):
    if prepared.seating is None:
        return True
    return bool(np.all(prepared.seating == 1.0))


def independent_banks(prepared):
    """Leave shared impact drives to the posed bank's readout and audit."""
    shared = {part.index for part in getattr(prepared, "joint_drives", ())}
    pairs = zip(prepared.plan.groups, prepared.banks)
    return (pair for index, pair in enumerate(pairs) if index not in shared)


def _render_forced_banks_into(renderer, prepared, audio, unit):
    from .friction_batch import render_banks
    from .modal_energy_impacts import ModalEnergyError

    if not unit:
        raise ModalEnergyError(
            "Impact energy audit requires unit seating decay")
    extents = _pulse_extents(prepared)
    first = min((item[0] for item in extents), default=0)
    last = max((item[1] for item in extents), default=0)
    plans = []
    for compiled, bank in independent_banks(prepared):
        drive = _forced_bank_drive(bank, prepared, extents, first, last)
        members = tuple(member.id for member in compiled.group.members)
        plans.append((bank, drive, first, (compiled.group.id, members)))
    render_banks(renderer, plans, audio, prepared.n)


def _forced_bank_drive(bank, prepared, extents, first, last):
    from .modal_energy_impacts import _event_drive

    return _event_drive(bank, prepared, dict(enumerate(extents)))


def _pulse_extents(prepared):
    from .modal_energy_impacts import _event_onset, _pulse_extent

    return tuple(
        _pulse_extent(prepared.pulses[event], _event_onset(prepared, event),
                      prepared.n)
        for event in range(len(prepared.impact.contacts)))


def _render_radiation(renderer, prepared, audio):
    from .rigid.receiver import forced_latency

    if not prepared.direct:
        return
    delay = forced_latency(prepared.banks) if prepared.forced else 0
    _add_direct(renderer, prepared, audio[delay:])


def _add_direct(renderer, prepared, audio):
    if prepared.direct_transient is not None:
        _render_transient_radiation(renderer, prepared, audio)
        return
    _render_legacy_radiation(renderer, prepared, audio)


def _render_legacy_radiation(renderer, prepared, audio):
    from .rigid.mixin import _apply_radiation_events

    if prepared.radiation is None:
        return
    plan, events = prepared.radiation
    _apply_radiation_events(renderer, audio, plan, events)


def _render_transient_radiation(renderer, prepared, audio):
    from .rigid.mixin import _apply_radiation_events

    if prepared.radiation is not None:
        plan, events = prepared.radiation
        events = tuple(replace(event, sources=()) for event in events)
        _apply_radiation_events(renderer, audio, plan, events)
    prepared.direct_transient.render_into(audio)


@dataclass
class PreparedGroupSource:
    """The standalone authored group entry with its public finalizer."""

    prepared: PreparedGroupRender

    def render(self, renderer, obs) -> tuple[np.ndarray, dict]:
        audio, meta = self.prepared.render_raw(renderer)
        pcm, budget = renderer._finalize_pressure(audio, obs)
        return pcm, {**meta, **budget, "mechanism": obs.mechanism_kind}


@dataclass
class PreparedGroupTimeline:
    """Independent prepared intervals summed before one finalization."""

    timeline: object
    intervals: tuple[PreparedGroupRender, ...]

    def render(self, renderer, obs) -> tuple[np.ndarray, dict]:
        audio = np.zeros(obs.n_samples)
        interval_meta = self.render_into(renderer, audio)
        pcm, budget = renderer._finalize_pressure(audio, obs)
        from .group_timeline import _metadata

        return pcm, _metadata(self.timeline, interval_meta, budget)

    def render_into(self, renderer, audio):
        """Add every interval to one caller-owned final channel."""
        interval_meta = []
        for interval in self.intervals:
            interval_meta.append(interval.render_raw_into(renderer, audio))
        return interval_meta


def prepare_group_source(renderer, obs, *, forced=False):
    """Prepare the standalone group or every authored timeline interval."""
    if obs.group_objects:
        return _prepare_timeline(renderer, obs, forced)
    return _prepare_standalone(renderer, obs, forced)


def _prepare_standalone(renderer, obs, forced):
    from .group import authored_group_plan

    plan, impact = authored_group_plan(renderer, obs)
    prepared = prepare_group_render(
        renderer, plan, impact, obs.n_samples, seed=obs.seed,
        direct=obs.mechanism_kind == "group_impact", forced=forced)
    return PreparedGroupSource(prepared)


def _prepare_timeline(renderer, obs, forced):
    from .group_timeline import compile_authored_timeline

    timeline = compile_authored_timeline(obs)
    intervals = []
    for index, interval in enumerate(timeline.intervals):
        impact = compile_group_contact_law(
            interval.plan, interval.events, contact_kd=obs.contact_kd)
        intervals.append(prepare_group_render(
            renderer, interval.plan, impact, obs.n_samples,
            seed=obs.seed + index, direct=True, forced=forced))
    return PreparedGroupTimeline(timeline, tuple(intervals))


def prepare_group_render(renderer, plan, impact, n, *, seed, seating=None,
                         direct=True, forced=False) -> PreparedGroupRender:
    """Compile one shared pulse table and each group's pickup bank."""
    from .group import _check_contacts, _meta, driven_pickups

    meta = _meta(plan)
    envelope = _prepare_seating(seating, n, forced)
    if not plan.events:
        return PreparedGroupRender(
            plan, impact, n, seed, direct, (), None, None, None,
            envelope, None, meta, forced)
    _check_contacts(plan, impact)
    pickups = driven_pickups(plan, impact)
    rows, pulses, derivatives = renderer._prepare_principled_pulses(
        impact, n, envelope)
    banks = tuple(
        replace(item.compiled.bank,
                per_event_pickup_gains=pickups[item.group.id])
        for item in plan.groups)
    radiation = _prepare_radiation(
        renderer, plan, impact, pulses, derivatives, n, seed, direct)
    readonly(rows, pulses, derivatives, envelope)
    for bank in banks:
        readonly_bank(bank)
    return PreparedGroupRender(
        plan, impact, n, seed, direct, banks, rows, pulses, derivatives,
        envelope, radiation, meta, forced)


def _prepare_seating(seating, n, forced):
    from .group import _seating

    return None if forced else _seating(seating, n)


def _prepare_radiation(renderer, plan, impact, pulses, derivatives, n, seed,
                       direct):
    from .group import _radiation_plan
    from .rigid.radiation import build_radiation_events

    if not direct:
        return None
    radiation, rows = _radiation_plan(plan, impact)
    if not rows:
        return None
    indices = list(rows)
    events = build_radiation_events(
        renderer, radiation, pulses[indices], derivatives[indices], n, seed)
    events = tuple(replace(event, event_index=rows[event.event_index])
                   for event in events)
    _readonly_events(events)
    return radiation, events


def _readonly_events(events) -> None:
    for event in events:
        readonly(event.force, event.derivative, *event.sources)
