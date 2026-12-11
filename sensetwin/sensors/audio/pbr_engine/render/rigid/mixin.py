"""Rigid contact rendering: modal pulses, impulses and radiation."""
from __future__ import annotations
import math
import numpy as np
from ...core.constants import SR
from ...core.observation import CausalSceneObservation
from ..constants import _CAPTIVE_RELAXATION_S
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
from ..listener import (
    active_listener, listener_gain, listener_gain_track, propagate_compact,
    register_source_position,
)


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
        """Modal velocity from actuator impulse continuing after the elastic collision."""
        from scipy.signal import fftconvolve
        impulse, duration, peak_force = contact.measured_load
        residual = float(impulse) - float(np.sum(force)) / SR
        remaining = float(duration) - float(contact.law.tau_c_s)
        if residual <= 0.0 or remaining <= 1.0 / SR or not len(bank.frequency_hz):
            return
        # Align with the native 96-sample linear-phase decimator's 48-sample transport delay.
        start += 48 + round(contact.law.tau_c_s * SR)
        if start >= len(audio):
            return
        # Peak-bounded smooth residual force conserving impulse and honoring peak_force ceiling.
        res_force = _reconstruct_residual_pulse(residual, remaining, float(peak_force), SR)
        size = min(len(audio) - start, len(res_force))
        if size <= 0:
            return
        impulses = res_force[:size] / SR
        tail = min(len(audio)-start, math.ceil(SR*max(bank.rt60_s)))
        t = np.arange(tail)/SR
        # Same damped-velocity / complex Rayleigh Green function and signed pickup as the native solver.
        decay = np.log(1000.)/bank.rt60_s
        omega = 2*np.pi*bank.frequency_hz
        gain = bank.radiation_gain
        readout = bank.per_event_pickup_gains[event_index]*gain.real/bank.mass_kg
        quad_read = bank.per_event_pickup_gains[event_index]*gain.imag/bank.mass_kg
        track = _listener_readout(bank, len(audio))
        response = np.zeros(tail)
        for mode_index, (rate, w, gain, qg) in enumerate(
                zip(decay, omega, readout, quad_read)):
            env = np.exp(-rate * t)
            c_wt = np.cos(w * t)
            s_wt = np.sin(w * t)
            q_r = rate / w
            real, imag = _mode_listener_gain(
                track, bank, event_index, mode_index, start, tail, gain, qg)
            response += env * (
                real * (c_wt - q_r * s_wt)
                + imag * (-2.0 * q_r * c_wt - (1.0 - q_r * q_r) * s_wt)
            )
        contribution = fftconvolve(impulses,response)
        count = min(len(audio)-start,len(contribution))
        audio[start:start+count] += contribution[:count]

    def _radiate_contacts(self, audio, plan, pulses, derivatives, pair_seed):
        from .radiation import build_radiation_events

        events = build_radiation_events(
            self, plan, pulses, derivatives, len(audio), pair_seed)
        _apply_radiation_events(self, audio, plan, events)
        if plan.enclosure_work_j:
            self._bound_enclosure_pressure(audio, plan)

    @staticmethod
    def _add_radiation(audio, source, contact, start: int):
        """Add source strength at listener geometry, not scaled 1 m audio."""
        if active_listener.get() is None:
            audio[start:start+len(source)] += source
            return
        track = np.zeros(len(audio))
        size = min(len(source), len(audio) - start)
        track[start:start + size] = source[:size]
        audio += propagate_compact(track, contact.position_m, len(audio))

    def _bound_enclosure_pressure(self, audio, plan):
        # Pressure is in Pa at one metre. The hemispherical sum includes the
        # direct pulse, bending front and all ringing modes of both bodies.
        # Credit work at each strike, so overlapping tails cannot spend a
        # future strike's energy. Only an overdriven port needs sample updates.
        strikes = sorted((math.floor(c.time_s*SR), work, c.cutoff_hz)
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


def _apply_radiation_events(renderer, audio, plan, events) -> None:
    """Add prepared sources in their original contact and radiation order."""
    for event in events:
        _apply_radiation_event(renderer, audio, plan, event)


def _apply_radiation_event(renderer, audio, plan, event) -> None:
    contact = event.contact
    start = math.floor(contact.time_s * SR)
    _register_contact_listener(contact)
    if contact.measured_load and plan.punch_mass_kg <= 0.0:
        renderer._driven_load(
            audio, start, _receiver(plan, event.event_index),
            event.event_index, contact, event.force)
    for source in event.sources:
        renderer._add_radiation(audio, source, contact, start)


def _mode_listener_gain(track, bank, event_index, mode_index, start, tail,
                        real, imag):
    if track is None:
        return real, imag
    gains = track[mode_index, start:start+tail]
    pickup = bank.per_event_pickup_gains[event_index, mode_index]
    mass = bank.mass_kg[mode_index]
    return gains.real*pickup/mass, gains.imag*pickup/mass


def _contact_front_source(plan, contact, force, direct, size, count,
                          start, pair_seed):
    """Resolved acceleration or legacy texture transfer at the contact."""
    if plan.resolved_contact:
        return direct*contact.direct_pa_per_n_s
    excitation = np.zeros(count)
    excitation[:len(direct)] = direct*contact.direct_pa_per_n_s
    rng = np.random.default_rng(pair_seed + start)
    excitation[:size] += (force[:size]*rng.standard_normal(size)
                          * contact.texture_pa_per_n)
    return sosfilt(
        butter(4, contact.cutoff_hz, fs=SR, output="sos"), excitation)


def _listener_readout(bank, n: int):
    listener = active_listener.get()
    if listener is None:
        return None
    if listener.moving:
        return listener_gain_track(bank, n)
    gains = np.asarray(listener_gain(bank), dtype=complex)
    return np.repeat(gains[:, None], n, axis=1)


def _register_contact_listener(contact) -> None:
    if active_listener.get() is None:
        return
    if contact.position_m is None:
        raise ValueError("A spatial contact needs position_m")
    register_source_position(contact.position_m, contact.time_s)
