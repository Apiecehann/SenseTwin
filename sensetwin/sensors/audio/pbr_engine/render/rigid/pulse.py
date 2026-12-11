"""Modal impulse pulses and the native principled kernel call."""
from __future__ import annotations
import ctypes as C
import math
import numpy as np
from ...core.constants import AIR_IMPEDANCE, SR
from ...physics.impact.fields import CompiledImpactPlan
from ..constants import GLOBAL_MIC_GAIN, _CAPTIVE_RELAXATION_S
from ...core.contact_law import hertz_duration, reduced_modulus
from ..native_buffer import float64_buffer_address
from ..listener import (
    active_listener, listener_gain, listener_gain_track, propagate_compact,
    register_source_position,
)


class RigidPulseMixin:
    @staticmethod
    def _render_modal_impacts(bank, events, n_samples, moving_mass, material, receiver, *, include_direct: bool = True):
        """Finite-duration contact impulses excite a bank with energy-bounded SI velocity pickups."""
        out = np.zeros(n_samples)
        if n_samples <= 0:
            return out
        impedance = math.sqrt(receiver.density_kg_m3*receiver.contact_modulus_pa)
        air = AIR_IMPEDANCE
        transmission = 4*air*impedance/(air+impedance)**2
        radius = (3*moving_mass/(4*math.pi*material.density_kg_m3))**(1/3)
        stiffness = reduced_modulus(material, receiver)
        clip_end = n_samples / float(SR)
        pickups_2d = np.asarray(bank.per_event_pickup_gains, dtype=np.float64)
        n_rows = pickups_2d.shape[0] if pickups_2d.ndim == 2 else 0
        track = _modal_gain_track(bank, n_samples)
        for ev_idx, event in enumerate(events):
            if not (0.0 <= event.time_s < clip_end) or event.energy_j <= 0.0:
                continue
            at = int(round(event.time_s * SR))
            if at < 0 or at >= n_samples:
                continue
            speed = abs(event.v_impact_m_s or math.sqrt(2*event.energy_j/moving_mass))
            tau = event.tau_c_s or hertz_duration(moving_mass,radius,stiffness,speed)
            width = max(2, math.ceil(tau*SR))
            pulse = np.sin(math.pi*(np.arange(width)+.5)/width)
            impulse = math.sqrt(2*moving_mass*event.energy_j)
            # Compact compression wave from the change in contact force.
            if include_direct:
                _accumulate_direct(out, event, pulse, at, air, transmission)
            if len(bank.frequency_hz) == 0 or n_rows == 0:
                continue
            # Use per-event pickup row when provided, otherwise broadcast row 0 deliberately.
            row_p = pickups_2d[ev_idx] if ev_idx < n_rows else pickups_2d[0]
            # Bound total deposited modal kinetic energy (1/2)*J^2*sum(p_j^2/M_j) <= E_in.
            y_tot = float(np.sum((row_p ** 2) / bank.mass_kg))
            eff_impulse = min(impulse, math.sqrt(2.0 * event.energy_j / y_tot)) if y_tot > 0.0 else 0.0
            if eff_impulse <= 0.0:
                continue
            pulse_norm = pulse / pulse.sum()
            modes = zip(bank.frequency_hz, bank.rt60_s, bank.mass_kg,
                        bank.radiation_gain, row_p)
            for mode_index, (hz, rt, mass, gain, pickup) in enumerate(modes):
                if pickup == 0.0 or (track is None and gain == 0.0):
                    continue
                size = min(n_samples-at, math.ceil(rt*SR)+width)
                t = np.arange(size)/SR
                gamma = math.log(1000.0) / rt
                w = 2.0 * math.pi * hz
                q = gamma / w
                env = np.exp(-gamma * t)
                velocity = env * (np.cos(w * t) - q * np.sin(w * t))
                accel = env * (
                    -2.0 * q * np.cos(w * t)
                    - (1.0 - q * q) * np.sin(w * t)
                )
                if track is None:
                    response = gain.real * velocity + gain.imag * accel
                    out[at:at+size] += (eff_impulse * pickup / mass
                                        * np.convolve(
                                            response, pulse_norm)[:size])
                    continue
                velocity = np.convolve(velocity, pulse_norm)[:size]
                accel = np.convolve(accel, pulse_norm)[:size]
                gains = track[mode_index, at:at+size]
                readout = gains.real * velocity + gains.imag * accel
                out[at:at+size] += eff_impulse * pickup / mass * readout
        return GLOBAL_MIC_GAIN*out

    @staticmethod
    def _contact_pulse_stride(contact) -> int:
        # Hunt-Crossley damped rebound duration scales with b = diss_hc * v as ~tau * b^0.65.
        b_hc = max(0.0, float(contact.law.diss_hc) * float(contact.velocity_m_s))
        factor = max(8.0, 2.5 + 1.2 * (b_hc ** 0.65))
        return math.ceil(SR * float(contact.law.tau_c_s) * factor) + 128

    def _principled_native(self, plan: CompiledImpactPlan, n, seating):
        def modes(bank):
            return np.column_stack((bank.frequency_hz, bank.rt60_s,
                                    bank.mass_kg,
                                    bank.radiation_gain.real))
        a, b = plan.body_a, plan.body_b
        rows = np.array([(c.time_s, c.velocity_m_s, c.mass_eff_kg, c.law.k_hertz,
                          c.law.diss_hc, c.law.tau_c_s) for c in plan.contacts], dtype=np.float64)
        # Room for heavily damped Hunt-Crossley release and the causal decimation filter tail.
        stride = max(self._contact_pulse_stride(c) for c in plan.contacts)
        pulses = np.zeros((len(rows), stride))
        derivatives = np.zeros_like(pulses)
        audio, force, df = (np.zeros(n) for _ in range(3))
        # Causal rail-punch receiver dispatch: always advance body_b via single chronological
        # slab solver whenever punch_mass_kg > 0 so appending a late hold never alters earlier strikes!
        held = plan.punch_mass_kg > 0.0
        modes_a = np.ascontiguousarray(modes(a), dtype=np.float64)
        native_b = np.ascontiguousarray(modes(b)[:0] if held else modes(b), dtype=np.float64)
        pickup_a = np.ascontiguousarray(a.per_event_pickup_gains, dtype=np.float64)
        native_pickup_b = np.ascontiguousarray(b.per_event_pickup_gains[:, :len(native_b)], dtype=np.float64)
        seating_arr = np.ascontiguousarray(seating, dtype=np.float64)
        if seating_arr.ndim != 1 or len(seating_arr) != n:
            raise ValueError(f"seating_decay length mismatch: got {seating_arr.shape}, expected ({n},)")
        if len(modes_a) > 0 and pickup_a.shape != (len(rows), len(modes_a)):
            raise ValueError(f"ev_pickup_a shape mismatch: got {pickup_a.shape}, expected ({len(rows)}, {len(modes_a)})")
        if len(native_b) > 0 and native_pickup_b.shape != (len(rows), len(native_b)):
            raise ValueError(f"ev_pickup_b shape mismatch: got {native_pickup_b.shape}, expected ({len(rows)}, {len(native_b)})")
        has_quad_a = len(modes_a) > 0
        has_quad_b = (not held) and len(native_b) > 0
        if has_quad_a and np.asarray(a.radiation_gain).shape != (len(modes_a),):
            raise ValueError(
                "radiation_gain length mismatch: "
                f"{np.asarray(a.radiation_gain).shape} vs {len(modes_a)}"
            )
        if has_quad_b and np.asarray(b.radiation_gain).shape != (len(native_b),):
            raise ValueError(
                "radiation_gain length mismatch: "
                f"{np.asarray(b.radiation_gain).shape} vs {len(native_b)}"
            )
        if not hasattr(self.sdt_so, "sdt_pbr_render_principled_impacts_quad"):
            raise RuntimeError(
                "Rigid contact requires the native principled impact kernel")
        qa_arr = (np.ascontiguousarray(a.radiation_gain.imag)
                  if has_quad_a else None)
        qb_arr = (np.ascontiguousarray(b.radiation_gain.imag)
                  if has_quad_b else None)
        p_qa = (float64_buffer_address(qa_arr)
                if qa_arr is not None else C.POINTER(C.c_double)())
        p_qb = (float64_buffer_address(qb_arr)
                if qb_arr is not None else C.POINTER(C.c_double)())
        if active_listener.get() is None:
            rc = self.sdt_so.sdt_pbr_render_principled_impacts_quad(
                modes_a, len(modes_a), p_qa, pickup_a,
                native_b, len(native_b), p_qb, native_pickup_b,
                rows, len(rows), seating_arr, SR, audio, force, df,
                pulses, derivatives, stride, n)
        else:
            rc = self._native_listener_render(
                a, b, modes_a, native_b, p_qa, p_qb, pickup_a,
                native_pickup_b, rows, seating_arr, audio, force, df,
                pulses, derivatives, stride, n)
        if rc:
            raise RuntimeError(f"Principled native impact solver returned {rc}")
        if held:
            from ...physics.loaded.receiver import held_receiver
            held_receiver(audio, plan, pulses, SR)
        return audio, force, df, pulses, derivatives

    def _native_listener_render(self, a, b, modes_a, modes_b, quad_a, quad_b,
                                pickup_a, pickup_b, rows, seating, audio,
                                force, df, pulses, derivatives, stride, n):
        """Direct per-sample listener projection through the new native ABI."""
        export = getattr(
            self.sdt_so, "sdt_pbr_render_principled_impacts_quad_listener",
            None)
        if export is None:
            raise RuntimeError("Listener rendering requires the listener ABI")
        real_a, imag_a, scale_a = _native_listener_gains(a, n)
        real_b, imag_b, scale_b = _native_listener_gains(b, n)
        return export(
            modes_a, len(modes_a), quad_a, _gain_pointer(real_a),
            _gain_pointer(imag_a), scale_a, pickup_a,
            modes_b, len(modes_b), quad_b, _gain_pointer(real_b),
            _gain_pointer(imag_b), pickup_b,
            rows, len(rows), seating, SR, audio, force, df,
            pulses, derivatives, stride, n)


def _modal_gain_track(bank, n: int):
    listener = active_listener.get()
    if listener is None:
        return None
    if listener.moving:
        return listener_gain_track(bank, n)
    gains = np.asarray(listener_gain(bank), dtype=complex)
    return np.repeat(gains[:, None], n, axis=1)


def _accumulate_direct(out, event, pulse, at, air, transmission):
    edge = np.diff(pulse, prepend=0., append=0.)
    size = min(len(edge), len(out) - at)
    strength = (edge[:size]/np.linalg.norm(edge)
                * math.sqrt(SR*event.energy_j*air*transmission/(4*math.pi)))
    if active_listener.get() is None:
        out[at:at+size] += strength
        return
    source = np.zeros(len(out))
    source[at:at+size] = strength
    out += _event_listener_source(source, event)


def _native_listener_gains(bank, n: int):
    if not len(bank.frequency_hz):
        return None, None, 0
    if active_listener.get().moving:
        gains = listener_gain_track(bank, n).ravel()
        return np.ascontiguousarray(gains.real), np.ascontiguousarray(
            gains.imag), n
    gains = np.asarray(listener_gain(bank), dtype=complex)
    return np.ascontiguousarray(gains.real), np.ascontiguousarray(
        gains.imag), 0


def _gain_pointer(values):
    if values is None:
        return None
    return float64_buffer_address(values)


def _event_listener_source(source, event):
    position = getattr(event, "position_m", None)
    if position is None:
        raise ValueError("A spatial direct event needs position_m")
    register_source_position(position, event.time_s)
    return propagate_compact(source, position, len(source))
