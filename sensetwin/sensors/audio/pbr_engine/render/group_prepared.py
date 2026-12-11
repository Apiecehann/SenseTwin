"""Per-observation prepared authored group and timeline source plans."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..physics.group.contact_law import compile_group_contact_law
from .prepared import readonly, readonly_bank


@dataclass(frozen=True)
class PreparedGroupRender:
    """One group interval's shared pulses and additive modal banks."""

    plan: object
    impact: object
    n: int
    seed: int
    direct: bool
    banks: tuple
    rows: np.ndarray | None
    pulses: np.ndarray | None
    derivatives: np.ndarray | None
    seating: np.ndarray
    radiation: tuple
    meta: dict

    def render_raw(self, renderer) -> tuple[np.ndarray, dict]:
        """Render pre-microphone pressure without public finalization."""
        audio = _render_banks(renderer, self)
        _render_radiation(renderer, self, audio)
        return audio, dict(self.meta)


def _render_banks(renderer, prepared):
    audio = np.zeros(prepared.n)
    for bank in prepared.banks:
        audio += renderer._render_principled_bank_from_pulses(
            bank, prepared.rows, prepared.pulses, prepared.n,
            prepared.seating)
    return audio


def _render_radiation(renderer, prepared, audio):
    from .rigid.mixin import _apply_radiation_events

    if not prepared.direct or not prepared.radiation:
        return
    plan, events = prepared.radiation
    _apply_radiation_events(renderer, audio, plan, events)
    if plan.enclosure_work_j:
        renderer._bound_enclosure_pressure(audio, plan)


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
        from .group_timeline import _metadata

        audio = np.zeros(obs.n_samples)
        interval_meta = []
        for interval in self.intervals:
            pressure, meta = interval.render_raw(renderer)
            audio += pressure
            interval_meta.append(meta)
        pcm, budget = renderer._finalize_pressure(audio, obs)
        return pcm, _metadata(self.timeline, interval_meta, budget)


def prepare_group_source(renderer, obs):
    """Prepare the standalone group or every authored timeline interval."""
    if obs.group_objects:
        return _prepare_timeline(renderer, obs)
    return _prepare_standalone(renderer, obs)


def _prepare_standalone(renderer, obs):
    from .group import authored_group_plan

    plan, impact = authored_group_plan(renderer, obs)
    prepared = prepare_group_render(
        renderer, plan, impact, obs.n_samples, seed=obs.seed,
        direct=obs.mechanism_kind == "group_impact")
    return PreparedGroupSource(prepared)


def _prepare_timeline(renderer, obs):
    from .group_timeline import compile_authored_timeline

    timeline = compile_authored_timeline(obs)
    intervals = []
    for index, interval in enumerate(timeline.intervals):
        impact = compile_group_contact_law(
            interval.plan, interval.events, contact_kd=obs.contact_kd)
        intervals.append(prepare_group_render(
            renderer, interval.plan, impact, obs.n_samples,
            seed=obs.seed + index, direct=True))
    return PreparedGroupTimeline(timeline, tuple(intervals))


def prepare_group_render(renderer, plan, impact, n, *, seed, seating=None,
                         direct=True) -> PreparedGroupRender:
    """Compile one shared pulse table and each group's bounded pickup bank."""
    from .group import _bounded, _check_contacts, _meta, _seating

    meta = _meta(plan)
    if not plan.events:
        return PreparedGroupRender(
            plan, impact, n, seed, direct, (), None, None, None,
            _seating(seating, n), None, meta)
    _check_contacts(plan, impact)
    envelope = _seating(seating, n)
    pickups = _bounded(plan, impact)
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
        envelope, radiation, meta)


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
    _readonly_events(events)
    return radiation, events


def _readonly_events(events) -> None:
    for event in events:
        readonly(event.force, event.derivative, *event.sources)
