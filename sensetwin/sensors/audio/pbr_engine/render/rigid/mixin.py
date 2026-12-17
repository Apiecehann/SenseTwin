"""Rigid contact rendering: modal pulses, impulses and radiation."""
from __future__ import annotations
from contextvars import ContextVar
import math
import numpy as np
from ...core.constants import C_AIR, SR
from ...core.observation import CausalSceneObservation
from ...physics.loaded.kernels import _reconstruct_residual_pulse
from scipy.signal import butter
from scipy.signal import sosfilt

from dataclasses import dataclass
from typing import Any
from .contact import _stage_contact_inputs, _stage_impact_plan
from .slide import _stage_slide_fields, _stage_slide_render
from .receiver import _receiver
from .finalize import _stage_contact_finalize
from .pulse import RigidPulseMixin
from ..pressure_budget import FULL_FIELD_CREDIT_SCALE
from ..listener import active_listener, register_source_position
from ..listener_geometry import retarded_geometry
from .readout import _listener_readout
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

    @staticmethod
    def _driven_load(audio, start, bank, event_index, contact, force):
        """Modal velocity from the post-contact actuator impulse."""
        from scipy.signal import fftconvolve

        window = _driven_window(audio, start, bank, contact, force)
        if window is None:
            return
        start, res_force, size, tail = window
        response = _driven_response(bank, event_index, start, tail)
        contribution = fftconvolve(res_force[:size] / SR, response)
        count = min(len(audio) - start, len(contribution))
        audio[start:start + count] += contribution[:count]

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
        # Pressure is in Pa at one metre. The hemispherical sum includes the
        # direct pulse, bending front and all ringing modes of both bodies.
        # Credit work at each strike, so overlapping tails cannot spend a
        # future strike's energy. Only an overdriven port needs sample updates.
        strikes = sorted(
            (math.floor(c.time_s * SR), work, c.cutoff_hz)
            for c, work in zip(plan.contacts, plan.enclosure_work_j))
        balance = 0.  # Sum of squared one-metre pressure samples available.
        for i, (start, work, cutoff) in enumerate(strikes):
            balance += work * FULL_FIELD_CREDIT_SCALE
            end = strikes[i+1][0] if i+1 < len(strikes) else len(audio)
            segment = audio[start:end]
            if not len(segment):
                continue
            # Release at most one contact-bandwidth energy decay per sample.
            fraction = -math.expm1(-4*math.pi*cutoff/SR)
            demand = np.sum(segment**2)
            if demand <= fraction*balance:
                balance -= demand
                continue
            for j, pressure in enumerate(segment):
                available = max(0., balance*fraction)
                if pressure**2 > available:
                    segment[j] = math.copysign(math.sqrt(available), pressure)
                balance -= segment[j]**2

def _residual_drive(bank, contact, force):
    impulse, duration, _peak = contact.measured_load
    residual = float(impulse) - float(np.sum(force)) / SR
    remaining = float(duration) - float(contact.law.tau_c_s)
    if residual <= 0.0 or remaining <= 1.0 / SR or not len(bank.frequency_hz):
        return None, None
    return residual, remaining

def _driven_start(audio, start, contact):
    start += 48 + round(contact.law.tau_c_s * SR)
    return start if start < len(audio) else None

def _driven_window(audio, start, bank, contact, force):
    residual, remaining = _residual_drive(bank, contact, force)
    if residual is None:
        return None
    # Native 96-sample linear-phase decimator transport delay.
    start = _driven_start(audio, start, contact)
    if start is None:
        return None
    return _drive_samples(audio, start, bank, contact, residual, remaining)


def _drive_samples(audio, start, bank, contact, residual, remaining):
    res_force = _reconstruct_residual_pulse(
        residual, remaining, float(contact.measured_load[2]), SR)
    size = min(len(audio) - start, len(res_force))
    tail = min(len(audio) - start, math.ceil(SR * max(bank.rt60_s)))
    if size <= 0 or tail <= 0:
        return None
    return start, res_force, size, tail

def _driven_response(bank, event_index, start, tail):
    t = np.arange(tail) / SR
    decay = np.log(1000.0) / bank.rt60_s
    omega = 2.0 * np.pi * bank.frequency_hz
    readout = (bank.per_event_pickup_gains[event_index]
               * bank.radiation_gain.real / bank.mass_kg)
    quad_read = (bank.per_event_pickup_gains[event_index]
                 * bank.radiation_gain.imag / bank.mass_kg)
    track = _listener_readout(bank, start, start + tail)
    response = np.zeros(tail)
    for index, (rate, w, gain, qg) in enumerate(
            zip(decay, omega, readout, quad_read)):
        real, imag = _mode_listener_gain(
            track, bank, event_index, index, start, tail, gain, qg)
        response += _damped_mode(t, rate, w, real, imag)
    return response

def _damped_mode(t, rate, w, real, imag):
    env = np.exp(-rate * t)
    cosine, sine = np.cos(w * t), np.sin(w * t)
    ratio = rate / w
    return env * (
        real * (cosine - ratio * sine)
        + imag * (-2.0 * ratio * cosine - (1.0 - ratio * ratio) * sine))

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
    if contact.measured_load and plan.punch_mass_kg <= 0.0:
        renderer._driven_load(
            audio, start, _receiver(plan, event.event_index),
            event.event_index, contact, event.force)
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
