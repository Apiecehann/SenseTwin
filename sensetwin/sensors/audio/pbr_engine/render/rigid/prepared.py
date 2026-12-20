"""Compiled rigid source fragments reused by every microphone."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from ...core.constants import SR
from ..listener import active_listener
from ..prepared import readonly, readonly_bank


@dataclass(frozen=True)
class PreparedImpact:
    """One independent contact plan, pulse table and direct source tracks."""

    plan: object
    seating: np.ndarray
    rows: np.ndarray
    pulses: np.ndarray
    derivatives: np.ndarray
    radiation: tuple

    def render(self, renderer) -> np.ndarray:
        """Read out both banks and apply this plan's direct radiation."""
        audio = np.zeros(len(self.seating))
        self.render_into(renderer, audio)
        return audio

    def render_into(self, renderer, audio: np.ndarray) -> None:
        """Add this impact to a shared caller-owned final accumulator."""
        if self.plan.punch_mass_kg > 0.0 and active_listener.get() is not None:
            raise ValueError(
                "Held receiver and rail-punch microphone geometry "
                "is unsupported")
        from .enclosure import prescribed_enclosure, render_enclosure

        if prescribed_enclosure(self.plan):
            render_enclosure(renderer, self, self.plan, self.radiation,
                             _render_banks, audio)
            return
        self._render_local(renderer, audio)

    def _render_local(self, renderer, audio):
        from ...physics.loaded.receiver import held_receiver
        from .mixin import _apply_radiation_events

        _render_banks(renderer, self, audio)
        if self.plan.punch_mass_kg > 0.0:
            held_receiver(audio, self.plan, self.pulses, SR)
        _apply_radiation_events(renderer, audio, self.plan, self.radiation)
        if self.plan.enclosure_work_j:
            renderer._bound_enclosure_pressure(audio, self.plan)


@dataclass
class PreparedRigidSource:
    """A rigid observation's primary, landing and independent rail plans."""

    state: object
    primary: PreparedImpact | None
    landing: PreparedImpact | None
    rail: PreparedImpact | None

    def render(self, renderer, obs) -> tuple[np.ndarray, dict]:
        """Render fresh reference or listener pressure and finalize it."""
        from .finalize import _stage_contact_finalize

        if active_listener.get() is not None:
            _validate_positions(obs)
        self.state.audio = _render_impacts(renderer, self, obs.n_samples)
        self.state.prepared_rail = self.rail
        return _stage_contact_finalize(renderer, self.state)


def prepare_rigid_source(renderer, obs):
    """Compile supported rigid impacts once, or decline the fast path."""
    from .contact import (
        _compile_contact_plan, _compile_landing_plan, _stage_contact_inputs)
    from .mixin import RigidContactState
    from .slide import _stage_slide_fields, _stage_slide_render

    state = RigidContactState(obs=obs)
    _stage_contact_inputs(renderer, state)
    _compile_contact_plan(renderer, state)
    _stage_slide_fields(renderer, state)
    _stage_slide_render(renderer, state)
    if not _supported(state):
        return None
    primary = _prepare_impact(
        renderer, state, state.plan, _seating(renderer, state))
    landing = _prepare_impact(
        renderer, state, _compile_landing_plan(state), np.ones(state.n))
    rail = _prepare_rail(renderer, state)
    readonly(state.plan.body_a.frequency_hz, state.plan.body_b.frequency_hz)
    return PreparedRigidSource(state, primary, landing, rail)


def _supported(state) -> bool:
    if state.groups is not None or state.rail_loaded:
        return False
    return not (len(state.power) == state.n and np.any(state.power > 0.0))


def _seating(renderer, state):
    return renderer._seating_decay(
        state.obs, state.plan.contacts, state.a, state.b)


def _prepare_impact(renderer, state, plan, seating):
    if plan is None or not plan.contacts:
        return None
    rows, pulses, derivatives = renderer._prepare_principled_pulses(
        plan, state.n, seating)
    radiation = _radiation(renderer, state, plan, pulses, derivatives)
    readonly(rows, pulses, derivatives, seating)
    readonly_bank(plan.body_a)
    readonly_bank(plan.body_b)
    _readonly_sources(radiation)
    return PreparedImpact(plan, seating, rows, pulses, derivatives, radiation)


def _prepare_rail(renderer, state):
    if not (state.guided and state.rail.get("dims_m") and state.rail_events):
        return None
    from ...evidence.materials import material_name
    from ...material.si.catalog import resolve_si_material
    from ...physics.bodies import BodyGeometrySpec
    from ..plan_cache import compile_cached_impact

    name = material_name(state.rail.get("material")) or "steel"
    material = resolve_si_material(name)
    dims = tuple(sorted(state.rail["dims_m"], reverse=True))
    mass = material.density_kg_m3 * math.prod(dims)
    geometry = BodyGeometrySpec(material.name, "flat_plate", mass, dims)
    from . import finalize

    plan = compile_cached_impact(
        state.mov_mat, material, state.moving, geometry, state.rail_events,
        compiler=finalize.compile_two_body_impact_plan)
    return _prepare_impact(renderer, state, plan, np.ones(state.n))


def _radiation(renderer, state, plan, pulses, derivatives):
    from .radiation import build_radiation_events

    return build_radiation_events(
        renderer, plan, pulses, derivatives, state.n, state.seed)


def _readonly_sources(events) -> None:
    for event in events:
        readonly(event.force, event.derivative, *event.sources)


def _render_banks(renderer, prepared, audio=None):
    from .prepared_render import render_banks

    if audio is None:
        audio = np.zeros(len(prepared.seating))
    render_banks(renderer, prepared, audio, _banks(prepared.plan))
    return audio


def _render_impacts(renderer, prepared, count):
    audio = np.zeros(count)
    if prepared.primary is not None:
        prepared.primary.render_into(renderer, audio)
    if prepared.landing is not None:
        prepared.landing.render_into(renderer, audio)
    return audio


def _banks(plan):
    if plan.punch_mass_kg > 0.0:
        return (plan.body_a,)
    return (plan.body_a, plan.body_b)


def _validate_positions(obs) -> None:
    end = min(obs.duration_s, obs.n_samples / SR)
    if any(0 <= event.time_s < end
           and (event.measured_load is not None or event.energy_j > 0)
           and event.position_m is None for event in obs.events):
        raise ValueError("A spatial strike needs position_m")
