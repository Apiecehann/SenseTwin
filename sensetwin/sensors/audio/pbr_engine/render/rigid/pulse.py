"""Native modal impulse pulse preparation and principled batch jobs."""
from __future__ import annotations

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
                              receiver, *, include_direct: bool = True,
                              seating=None):
        """Excite a bank with SI velocity pickups."""
        return render_modal_impacts(
            bank, events, n_samples, moving_mass, material, receiver,
            include_direct=include_direct, seating=seating)

    @staticmethod
    def _contact_pulse_stride(contact) -> int:
        # Damped rebound duration scales as tau * (diss_hc * velocity)**0.65.
        b_hc = max(0.0, float(contact.law.diss_hc)
                   * float(contact.velocity_m_s))
        factor = max(8.0, 2.5 + 1.2 * b_hc ** 0.65)
        stride = math.ceil(SR * float(contact.law.tau_c_s) * factor) + 128
        measured = getattr(contact, "measured_load", None)
        if measured is not None:
            stride = max(stride, math.ceil(SR * float(measured[1])) + 128)
        return stride

    def _principled_native(self, plan: CompiledImpactPlan, n, seating):
        from ...physics.loaded.receiver import held_receiver
        from .batch import impact_job, run

        if not all(_generate_pulse(c) for c in plan.contacts):
            return self._prescribed(plan, n, seating)
        rows = _contact_rows(plan)
        stride = max(self._contact_pulse_stride(c) for c in plan.contacts)
        pulses = np.zeros((len(rows), stride))
        derivatives = np.zeros_like(pulses)
        audio, force, df = (np.zeros(n) for _ in range(3))
        run(self, [impact_job(
            plan, rows, seating, audio, force, df, pulses, derivatives,
            stride, n)], "Principled native impact solver failed")
        if plan.punch_mass_kg > 0.0:
            held_receiver(audio, plan, pulses, SR)
        return audio, force, df, pulses, derivatives

    def _prescribed(self, plan, n, seating):
        from ...physics.loaded.receiver import held_receiver
        from .prepared import _banks

        rows, pulses, df = self._prepare_principled_pulses(plan, n, seating)
        audio = np.zeros(n)
        for bank in _banks(plan):
            audio += self._render_principled_bank_from_pulses(
                bank, rows, pulses, n, seating)
        if plan.punch_mass_kg > 0.0:
            held_receiver(audio, plan, pulses, SR)
        return self._tracks(rows, pulses, df, audio, n)

    @staticmethod
    def _tracks(rows, pulses, df, audio, n):
        force, slope = np.zeros(n), np.zeros(n)
        for row, pulse, derivative in zip(rows, pulses, df):
            start = math.floor(row[0] * SR)
            size = min(n - start, len(pulse))
            if size > 0:
                force[start:start + size] += pulse[:size]
                slope[start:start + size] += derivative[:size]
        return audio, force, slope, pulses, df

    def _prepare_principled_pulses(self, plan, n, seating):
        """Generate only the shared event pulse and derivative tables."""
        if seating is not None:
            _seating_array(seating, n)
        rows = _contact_rows(plan)
        stride = max(self._contact_pulse_stride(c) for c in plan.contacts)
        pulses = np.zeros((len(rows), stride))
        derivatives = np.zeros_like(pulses)
        indices = [i for i, c in enumerate(plan.contacts)
                   if _generate_pulse(c)]
        if indices:
            _prepare_hertz(self, rows, indices, pulses, derivatives, n)
        _replace_measured_pulses(plan, pulses, derivatives)
        return rows, pulses, derivatives

    def _render_principled_bank_from_pulses(
            self, bank, rows, pulses, n, seating):
        """Add one bank's modal pressure from shared read-only pulses."""
        from .batch import pulse_bank_job, run

        real, imag, stride = _bank_readout_gains(bank, n)
        audio = np.zeros(n)
        run(self, [pulse_bank_job(
            bank, real, imag, stride, rows, _seating_array(seating, n),
            pulses, audio, n)], "Principled additive bank failed")
        return audio


def _prepare_hertz(renderer, rows, indices, pulses, derivatives, n):
    from .batch import prepare_job, run

    if len(indices) == len(rows):
        job = prepare_job(rows, pulses, derivatives, pulses.shape[1], n)
        run(renderer, [job], "Principled pulse solver failed")
        return
    force, slope = pulses[indices], derivatives[indices]
    job = prepare_job(rows[indices], force, slope, pulses.shape[1], n)
    run(renderer, [job], "Principled pulse solver failed")
    pulses[indices], derivatives[indices] = force, slope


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


def _generate_pulse(contact):
    """An unloaded point keeps its row with zero force and derivative."""
    return contact.measured_load is None and _pulse_mass(contact) != 0.


def _pulse_mass(contact):
    mass = getattr(contact, "pulse_mass_kg", None)
    return contact.mass_eff_kg if mass is None else mass


def _contact_rows(plan):
    return np.array([
        (c.time_s, c.velocity_m_s, _pulse_mass(c), c.law.k_hertz,
         c.law.diss_hc, c.law.tau_c_s) for c in plan.contacts
    ], dtype=np.float64).reshape(-1, 6)


def _replace_measured_pulses(plan, pulses, derivatives):
    """Use measured force evidence instead of a refitted Hertz amplitude."""
    from ...physics.loaded.kernels import _reconstruct_residual_pulse

    external = ((i, c) for i, c in enumerate(plan.contacts)
                if c.measured_load is not None)
    for index, contact in external:
        impulse, duration, peak = contact.measured_load
        measured = _reconstruct_residual_pulse(
            impulse, duration, peak, SR)
        if len(measured) > pulses.shape[1]:
            raise ValueError("measured impact pulse exceeds prepared stride")
        pulses[index].fill(0.0)
        derivatives[index].fill(0.0)
        pulses[index, :len(measured)] = measured
        derivatives[index, :len(measured) + 1] = SR * np.diff(
            measured, prepend=0.0, append=0.0)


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
