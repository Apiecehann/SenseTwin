"""Rigid contact rendering: modal pulses, impulses and radiation."""
from __future__ import annotations
import math
import numpy as np
from ...core.constants import AIR_IMPEDANCE, SR
from ...core.observation import CausalSceneObservation
from ..constants import _CAPTIVE_RELAXATION_S
from ...physics.loaded.kernels import _reconstruct_residual_pulse
from scipy.signal import butter
from scipy.signal import lfilter, sosfilt

from dataclasses import dataclass
from typing import Any
from .contact import _stage_contact_inputs, _stage_impact_plan
from .tail import _stage_slide_fields, _stage_slide_render
from .tail_final import _stage_contact_finalize
from .pulse import RigidPulseMixin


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
        readout = bank.per_event_pickup_gains[event_index]*bank.gain_rad/bank.mass_kg
        has_quad = bank.quadrature_gain is not None
        quad_read = (bank.per_event_pickup_gains[event_index]*bank.quadrature_gain/bank.mass_kg) if has_quad else np.zeros_like(readout)
        response = np.zeros(tail)
        for rate, w, gain, qg in zip(decay, omega, readout, quad_read):
            env = np.exp(-rate * t)
            c_wt = np.cos(w * t)
            s_wt = np.sin(w * t)
            q_r = rate / w
            if has_quad:
                response += env * (gain * (-2.0 * q_r * c_wt - (1.0 - q_r * q_r) * s_wt) - qg * (c_wt - q_r * s_wt))
            else:
                response += gain * env * (c_wt - q_r * s_wt)
        contribution = fftconvolve(impulses,response)
        count = min(len(audio)-start,len(contribution))
        audio[start:start+count] += contribution[:count]

    def _radiate_contacts(self, audio, plan, pulses, derivatives, pair_seed):
        # Retarded acceleration of an equivalent volume source. A sphere's
        # slice-area density integrates to 3u^2-2u^3 over transit fraction u.
        # Integrate each sample bin exactly to preserve impulse at any size.
        width = plan.acoustic_transit_s*SR
        u = np.minimum(np.arange(math.ceil(width)+1)/width, 1.)
        aperture = np.diff(u*u*(3-2*u))
        for index,(c, force, df) in enumerate(zip(plan.contacts, pulses, derivatives)):
            start = math.floor(c.time_s*SR)
            if c.measured_load and plan.punch_mass_kg <= 0.0:
                self._driven_load(audio,start,plan.body_b,index,c,force)
            stride = self._contact_pulse_stride(c)
            force, df = force[:stride], df[:stride]
            # Include the causal low-pass ring-down even for an isolated short pulse.
            count = min(len(audio)-start, len(force)+len(aperture)-1+math.ceil(8*SR/c.cutoff_hz))
            size = min(count, len(force))
            direct = np.convolve(df[:size], aperture)[:count]
            # The native derivative already has the Hertz pulse spectrum
            # and anti-alias filter. Retardation across the body is the
            # remaining spatial filter on rigid-body acceleration sound.
            if plan.resolved_contact:
                audio[start:start+len(direct)] += direct*c.direct_pa_per_n_s
            else:
                # Compatibility transfer for old observations with inferred geometry.
                excitation = np.zeros(count)
                excitation[:len(direct)] = direct*c.direct_pa_per_n_s
                rng = np.random.default_rng(pair_seed + start)
                excitation[:size] += force[:size]*rng.standard_normal(size)*c.texture_pa_per_n
                audio[start:start+count] += sosfilt(butter(4, c.cutoff_hz, fs=SR, output="sos"), excitation)
            if c.skin_pa_per_n:
                # The contact-radius breathing motion follows the compressive
                # force envelope over the loading half-cycle.
                skin = np.zeros(count)
                skin[:size] = force[:size]*c.skin_pa_per_n
                skin_lp = butter(2, min(.45*SR, .5/c.law.tau_c_s), fs=SR, output="sos")
                audio[start:start+count] += sosfilt(skin_lp, skin)
            for pressure,low,high in c.panel_fronts:
                high = min(high,.45*SR)
                if low < high:
                    length = min(len(audio)-start, len(force)+math.ceil(8*SR/(2*math.pi*low)))
                    drive = np.zeros(length)
                    drive[:min(length,len(force))] = force[:length]
                    band = butter(1,[low,high],btype="bandpass",fs=SR,output="sos")
                    audio[start:start+length] += pressure*sosfilt(band,drive)
            for port_index, port in enumerate(c.volume_radiators):
                # H(s) = s^2/(s^2+2*gamma*s+omega0^2). A full compression-
                # release cycle displaces zero net air; the force itself has DC.
                gamma = math.log(1000)/port.rt60_s
                omega0_sq = (2*math.pi*port.frequency_hz)**2+gamma**2
                k = 2*SR
                den = [k*k+2*gamma*k+omega0_sq, 2*(omega0_sq-k*k), k*k-2*gamma*k+omega0_sq]
                num = np.array([1., -2., 1.])*k*k*port.pressure_per_n
                length = min(len(audio)-start, len(force)+math.ceil(2*port.rt60_s*SR))
                padded_force = np.zeros(length)
                padded_force[:min(length, len(force))] = force[:length]
                pressure = lfilter(num, den, padded_force)
                # Add the missing coherence time in quadrature with the
                # contact pulse width. Long pulses already resolve the face.
                spread_sq = 1/port.coherent_bandwidth_hz**2 - 1/c.cutoff_hz**2
                if spread_sq > (2/SR)**2:
                    aperture_lp = butter(2, 1/math.sqrt(spread_sq), fs=SR, output="sos")
                    pressure = sosfilt(aperture_lp, pressure)
                if port.vent_time_s:
                    release = -math.expm1(-1/(SR*port.vent_time_s))
                    pressure = lfilter([release], [1., release-1.], pressure)
                    if port.puff_pa_per_n:
                        scattered = self._porous_breath(
                            pressure,
                            port.breath_band_hz,
                            (pair_seed, start, port_index),
                        )
                        pressure += scattered*(port.puff_pa_per_n/port.pressure_per_n)
                audio[start:start+length] += pressure
        if plan.enclosure_work_j:
            self._bound_enclosure_pressure(audio, plan)

    def _bound_enclosure_pressure(self, audio, plan):
        # Pressure is in Pa at one metre. The hemispherical sum includes the
        # direct pulse, bending front and all ringing modes of both bodies.
        # Credit work at each strike, so overlapping tails cannot spend a
        # future strike's energy. Only an overdriven port needs sample updates.
        strikes = sorted((math.floor(c.time_s*SR), work, c.cutoff_hz)
                         for c, work in zip(plan.contacts, plan.enclosure_work_j))
        balance = 0.  # Sum of squared one-metre pressure samples available.
        for i, (start, work, cutoff) in enumerate(strikes):
            balance += work * (SR * AIR_IMPEDANCE / (2*math.pi))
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
