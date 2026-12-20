"""Rigid contact rendering: modal pulses, impulses and radiation."""
from __future__ import annotations
from contextvars import ContextVar
import math
import numpy as np
from ...core.constants import C_AIR, SR
from ...core.observation import CausalSceneObservation
from scipy.signal import butter
from scipy.signal import sosfilt

from dataclasses import dataclass
from typing import Any
from .contact import _stage_contact_inputs, _stage_impact_plan
from .slide import _stage_slide_fields, _stage_slide_render
from .finalize import _stage_contact_finalize
from .pulse import RigidPulseMixin
from ..pressure_budget import FULL_FIELD_CREDIT_SCALE
from ..listener import active_listener, register_source_position
from ..listener_geometry import retarded_geometry
from .radiation import dipole_directivity

@dataclass
class RigidContactState:
    """Contact geometry, plan and slide fields for one rigid render."""

    obs: Any

class RigidMixin(RigidPulseMixin):
    def _render_principled_rigid_contact(self, obs: CausalSceneObservation):
        state = RigidContactState(obs=obs)
        _stage_contact_inputs(self, state)
        _stage_impact_plan(self, state)
        _stage_slide_fields(self, state)
        _stage_slide_render(self, state)

        return _stage_contact_finalize(self, state)

    def _radiate_contacts(self, audio, plan, pulses, derivatives, pair_seed):
        from .radiation import build_radiation_events

        events = build_radiation_events(
            self, plan, pulses, derivatives, len(audio), pair_seed)
        _apply_radiation_events(self, audio, plan, events)
        if plan.enclosure_work_j:
            self._bound_enclosure_pressure(audio, plan)

    @staticmethod
    def _add_radiation(audio, source, contact, start: int, normal=None):
        """Add source strength at listener geometry, not scaled 1 m audio."""
        if active_listener.get() is None:
            size = min(len(source), len(audio) - start)
            audio[start:start + size] += source[:size]
            return
        span = _radiation_span(source, contact, start, len(audio))
        if span is None:
            return
        first, stop, offset = span
        pressure = _propagate_radiation(
            source[offset:], contact.position_m, first, stop, len(audio),
            normal)
        audio[first:stop] += pressure

    def _bound_enclosure_pressure(self, audio, plan):
        from .enclosure import prescribed_enclosure
        if prescribed_enclosure(plan):
            raise ValueError("Enclosure needs isolated generated pressure")
        # Pressure is in Pa at one metre. The hemispherical sum includes the
        # direct pulse, bending front and all ringing modes of both bodies.
        # Credit work at each strike, so overlapping tails cannot spend a
        # future strike's energy. Only an overdriven port needs sample updates.
        strikes = sorted(
            (math.floor(c.time_s * SR), work, c.cutoff_hz)
            for c, work in zip(plan.contacts, plan.enclosure_work_j))
        _bound_strikes(audio, strikes)


def _bound_strikes(audio, strikes):
    balance = 0.
    stops = [row[0] for row in strikes[1:]] + [len(audio)]
    for (start, work, cutoff), end in zip(strikes, stops):
        balance += work * FULL_FIELD_CREDIT_SCALE
        fraction = -math.expm1(-4*math.pi*cutoff/SR)
        balance = _release(audio[start:end], fraction, balance)


def _release(segment, fraction, balance):
    demand = np.sum(segment**2)
    if demand <= fraction * balance:
        return balance - demand
    return _limited_release(segment, fraction, balance)


def _limited_release(segment, fraction, balance):
    for j, pressure in enumerate(segment):
        available = max(0., balance*fraction)
        if pressure**2 > available:
            segment[j] = math.copysign(math.sqrt(available), pressure)
        balance -= segment[j]**2
    return balance


def _apply_radiation_events(renderer, audio, plan, events) -> None:
    """Add prepared sources in their original contact and radiation order."""
    token = _radiation_bounds.set(_listener_bounds(active_listener.get()))
    try:
        for event in events:
            _render_radiation_event(renderer, audio, plan, event)
    finally:
        _radiation_bounds.reset(token)

def _apply_radiation_event(renderer, audio, plan, event) -> None:
    _apply_radiation_events(renderer, audio, plan, (event,))

def _render_radiation_event(renderer, audio, plan, event) -> None:
    contact = event.contact
    start = math.floor(contact.time_s * SR)
    _register_contact_listener(contact)
    for index, source in enumerate(event.sources):
        normal = getattr(event, "normal", None) if index == 0 else None
        renderer._add_radiation(audio, source, contact, start, normal)

_radiation_bounds = ContextVar("rigid_radiation_bounds", default=False)

def _listener_bounds(listener):
    if listener is None:
        return None
    values = np.asarray(listener.positions)
    if not _valid_positions(values):
        return None
    return np.min(values, axis=0), np.max(values, axis=0)

def _valid_positions(values):
    if values.ndim != 2 or values.shape[1] != 3:
        return False
    if not len(values):
        return False
    return bool(np.all(np.isfinite(values)))

def _radiation_span(source, contact, start, n):
    offset = max(0, -start)
    first = max(0, start)
    size = min(len(source) - offset, n - first)
    if size <= 0:
        return None
    margin = _arrival_margin(contact.position_m, n)
    stop = min(n, start + len(source) + margin)
    return first, stop, offset

def _arrival_margin(position, n):
    bounds = _radiation_bounds.get()
    if bounds is False:
        bounds = _listener_bounds(active_listener.get())
    if bounds is None:
        return n
    return _point_arrival_margin(position, bounds, n)

def _point_arrival_margin(position, bounds, n):
    point = np.asarray(position, dtype=float)
    if point.shape != (3,) or not np.all(np.isfinite(point)):
        return n
    low, high = bounds
    distance = float(np.linalg.norm(np.maximum(abs(low - point),
                                               abs(high - point))))
    return min(n, math.ceil(distance * SR / C_AIR) + 2)

def _propagate_radiation(source, position, start, stop, n, normal=None):
    source = source[:min(len(source), n - start)]
    distance, retarded = retarded_geometry(
        position, active_listener.get(), n, (start, stop))
    indices, strength = _source_axis(source, start)
    delayed = np.interp(retarded - start, indices, strength,
                        left=0.0, right=0.0)
    register_source_position(position)
    pressure = delayed * dipole_directivity(
        active_listener.get(), position, normal, start, stop) / distance
    if not np.all(np.isfinite(pressure)):
        raise ValueError("propagated pressure must be finite")
    return pressure

def _source_axis(source, start):
    first = 0 if start == 0 else -1
    prefix = () if start == 0 else (0.0,)
    indices = np.arange(first, len(source) + 1)
    strength = np.concatenate((prefix, source, [0.0]))
    return indices, strength

def _mode_listener_gain(track, bank, event_index, mode_index, start, tail,
                        real, imag):
    if track is None:
        return real, imag
    pickup = bank.per_event_pickup_gains[event_index, mode_index]
    mass = bank.mass_kg[mode_index]
    if track.ndim == 1:
        gain = track[mode_index]
        return gain.real * pickup / mass, gain.imag * pickup / mass
    gains = track[mode_index]
    return gains.real * pickup / mass, gains.imag * pickup / mass

def _contact_front_source(plan, contact, force, direct, size, count,
                           start, pair_seed):
    """Resolved acceleration or legacy texture transfer at the contact."""
    if plan.resolved_contact:
        return _resolved_front_source(contact, force, direct, count)
    excitation = np.zeros(count)
    excitation[:len(direct)] = direct*contact.direct_pa_per_n_s
    rng = np.random.default_rng(pair_seed + start)
    excitation[:size] += (force[:size]*rng.standard_normal(size)
                          * contact.texture_pa_per_n)
    return sosfilt(
        butter(4, contact.cutoff_hz, fs=SR, output="sos"), excitation)


def _resolved_front_source(contact, force, direct, count):
    cutoff = getattr(contact, "direct_cutoff_hz", 0.0)
    if cutoff <= 0.0:
        return direct * contact.direct_pa_per_n_s
    source = force[:count] * contact.direct_pa_per_n_s
    lowpass = butter(1, min(0.45 * SR, cutoff), fs=SR, output="sos")
    return sosfilt(lowpass, source)


def _register_contact_listener(contact) -> None:
    if active_listener.get() is None:
        return
    if contact.position_m is None:
        raise ValueError("A spatial contact needs position_m")
    register_source_position(contact.position_m, contact.time_s)
