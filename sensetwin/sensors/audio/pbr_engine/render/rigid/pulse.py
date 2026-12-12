"""Native modal impulse pulse preparation and principled kernel calls."""
from __future__ import annotations

import ctypes as C
import math

import numpy as np

from ...core.constants import SR
from ...physics.impact.fields import CompiledImpactPlan
from ..listener import active_listener, listener_gain, listener_gain_track
from ..native_buffer import float64_buffer_address
from .modal import render_modal_impacts


class RigidPulseMixin:
    @staticmethod
    def _render_modal_impacts(bank, events, n_samples, moving_mass, material,
                              receiver, *, include_direct: bool = True):
        """Excite a bank with energy-bounded SI velocity pickups."""
        return render_modal_impacts(
            bank, events, n_samples, moving_mass, material, receiver,
            include_direct=include_direct)

    @staticmethod
    def _contact_pulse_stride(contact) -> int:
        # Damped rebound duration scales as tau * (diss_hc * velocity)**0.65.
        b_hc = max(0.0, float(contact.law.diss_hc)
                   * float(contact.velocity_m_s))
        factor = max(8.0, 2.5 + 1.2 * b_hc ** 0.65)
        return math.ceil(SR * float(contact.law.tau_c_s) * factor) + 128

    def _principled_native(self, plan: CompiledImpactPlan, n, seating):
        a, b = plan.body_a, plan.body_b
        rows = _contact_rows(plan)
        stride = max(self._contact_pulse_stride(c) for c in plan.contacts)
        pulses = np.zeros((len(rows), stride))
        derivatives = np.zeros_like(pulses)
        audio, force, df = (np.zeros(n) for _ in range(3))
        held = plan.punch_mass_kg > 0.0
        arrays = _native_bank_arrays(a, b, rows, held)
        rc = _dispatch_native_impact(
            self, a, b, rows, arrays, _seating_array(seating, n),
            audio, force, df, pulses, derivatives, stride, n)
        if rc:
            raise RuntimeError(
                f"Principled native impact solver returned {rc}")
        if held:
            from ...physics.loaded.receiver import held_receiver
            held_receiver(audio, plan, pulses, SR)
        return audio, force, df, pulses, derivatives

    def _prepare_principled_pulses(self, plan, n, seating):
        """Generate only the shared event pulse and derivative tables."""
        if seating is not None:
            _seating_array(seating, n)
        rows = _contact_rows(plan)
        stride = max(self._contact_pulse_stride(c) for c in plan.contacts)
        pulses = np.zeros((len(rows), stride))
        derivatives = np.zeros_like(pulses)
        export = _prepare_pulse_export(self)
        rc = export(rows, len(rows), SR, pulses, derivatives, stride, n)
        if rc:
            raise RuntimeError(f"Principled pulse solver returned {rc}")
        return rows, pulses, derivatives

    def _render_principled_bank_from_pulses(
            self, bank, rows, pulses, n, seating):
        """Add one bank's modal pressure from shared read-only pulses."""
        export = getattr(
            self.sdt_so, "sdt_pbr_render_principled_bank_from_pulses", None)
        if export is None:
            raise RuntimeError(
                "Group rendering requires the additive bank ABI")
        modes = _native_modes(bank)
        pickup = np.ascontiguousarray(
            bank.per_event_pickup_gains, dtype=np.float64)
        real, imag, stride = _bank_readout_gains(bank, n)
        quad = _native_quad(bank)
        audio = np.zeros(n)
        rc = export(modes, len(modes), _gain_pointer(quad),
                    _gain_pointer(real), _gain_pointer(imag), stride, pickup,
                    rows, len(rows), _seating_array(seating, n), SR,
                    audio, pulses, pulses.shape[1], n)
        if rc:
            raise RuntimeError(f"Principled additive bank returned {rc}")
        return audio

    def _native_listener_render(self, a, b, modes_a, modes_b, quad_a, quad_b,
                                pickup_a, pickup_b, rows, seating, audio,
                                force, df, pulses, derivatives, stride, n):
        """Direct per-sample listener projection through the listener ABI."""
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


def _prepare_pulse_export(renderer):
    cached = getattr(renderer, "_principled_pulse_export", None)
    if cached is not None:
        return cached
    export = getattr(
        renderer.sdt_so, "sdt_pbr_render_principled_prepare_impact_pulses",
        None)
    if export is None:
        raise RuntimeError("Group pulses require the native impact ABI")
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    export.argtypes = [
        array, C.c_int, C.c_double, array, array, C.c_int, C.c_int,
    ]
    export.restype = C.c_int
    renderer._principled_pulse_export = export
    return export


def _native_bank_arrays(a, b, rows, held):
    modes_a = _native_modes(a)
    modes_b = _native_modes(b)
    native_b = modes_b[:0] if held else modes_b
    pickup_a = np.ascontiguousarray(
        a.per_event_pickup_gains, dtype=np.float64)
    pickup_b = np.ascontiguousarray(
        b.per_event_pickup_gains[:, :len(native_b)], dtype=np.float64)
    _check_pickup("a", pickup_a, rows, len(modes_a))
    _check_pickup("b", pickup_b, rows, len(native_b))
    _check_gain("a", a.radiation_gain, len(modes_a))
    _check_gain("b", b.radiation_gain, len(native_b))
    return modes_a, native_b, pickup_a, pickup_b


def _check_pickup(name, pickup, rows, count):
    if count and pickup.shape != (len(rows), count):
        raise ValueError(
            f"ev_pickup_{name} shape mismatch: {pickup.shape}, "
            f"expected {(len(rows), count)}")


def _check_gain(name, gain, count):
    if count and np.asarray(gain).shape != (count,):
        raise ValueError(
            f"radiation_gain length mismatch: {np.asarray(gain).shape} "
            f"vs {count}")


def _dispatch_native_impact(renderer, a, b, rows, arrays, seating,
                            audio, force, df, pulses, derivatives, stride, n):
    modes_a, modes_b, pickup_a, pickup_b = arrays
    quad_a_values = _quad_values(a, len(modes_a))
    quad_b_values = _quad_values(b, len(modes_b))
    quad_a = _gain_pointer(quad_a_values)
    quad_b = _gain_pointer(quad_b_values)
    if active_listener.get() is None:
        return _legacy_native_impact(
            renderer, modes_a, modes_b, quad_a, quad_b, pickup_a, pickup_b,
            rows, seating, audio, force, df, pulses, derivatives, stride, n)
    return renderer._native_listener_render(
        a, b, modes_a, modes_b, quad_a, quad_b, pickup_a, pickup_b,
        rows, seating, audio, force, df, pulses, derivatives, stride, n)


def _quad_values(bank, count):
    if not count:
        return None
    return _native_quad(bank)


def _legacy_native_impact(renderer, modes_a, modes_b, quad_a, quad_b,
                          pickup_a, pickup_b, rows, seating, audio, force, df,
                          pulses, derivatives, stride, n):
    export = getattr(
        renderer.sdt_so, "sdt_pbr_render_principled_impacts_quad", None)
    if export is None:
        raise RuntimeError("Rigid contact requires the native impact ABI")
    return export(
        modes_a, len(modes_a), quad_a, pickup_a,
        modes_b, len(modes_b), quad_b, pickup_b,
        rows, len(rows), seating, SR, audio, force, df,
        pulses, derivatives, stride, n)


def _contact_rows(plan):
    return np.array([
        (c.time_s, c.velocity_m_s, c.mass_eff_kg, c.law.k_hertz,
         c.law.diss_hc, c.law.tau_c_s) for c in plan.contacts
    ], dtype=np.float64).reshape(-1, 6)


def _native_modes(bank):
    return np.ascontiguousarray(np.column_stack((
        bank.frequency_hz, bank.rt60_s, bank.mass_kg,
        bank.radiation_gain.real,
    )), dtype=np.float64)


def _native_quad(bank):
    return np.ascontiguousarray(bank.radiation_gain.imag)


def _bank_readout_gains(bank, n):
    if active_listener.get() is not None:
        return _native_listener_gains(bank, n)
    real = np.ascontiguousarray(bank.radiation_gain.real)
    return real, _native_quad(bank), 0


def _seating_array(seating, n):
    values = np.ascontiguousarray(seating, dtype=np.float64)
    if values.shape != (n,):
        raise ValueError(
            f"seating_decay length mismatch: {values.shape}, expected {(n,)}")
    return values


def _native_listener_gains(bank, n: int):
    if not len(bank.frequency_hz):
        return None, None, 0
    if active_listener.get().moving:
        gains = listener_gain_track(bank, n).ravel()
        return (np.ascontiguousarray(gains.real),
                np.ascontiguousarray(gains.imag), n)
    gains = np.asarray(listener_gain(bank), dtype=complex)
    return (np.ascontiguousarray(gains.real),
            np.ascontiguousarray(gains.imag), 0)


def _gain_pointer(values):
    if values is None:
        return None
    return float64_buffer_address(values)
