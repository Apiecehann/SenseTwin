"""Test-only oracle for the native principled impact C ABI.

This module is never imported by production code. It mirrors the native
Hunt-Crossley pulse, the causal decimation and the complex modal bank so the
C++ kernel can be checked without a prebuilt SDT library.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.signal import firwin, lfilter, upfirdn


def hc_reference(v0, mass, k, hc, rate):
    """Drift-kick symplectic Euler reference for a unilateral HC contact."""
    x, v = 0.0, v0
    tau = 2.87 * (mass ** 2 / (0.5625 * k * k * v0)) ** 0.2
    sub = max(1, math.ceil(160.0 / (rate * tau)))
    dt = 1.0 / (rate * sub)
    peak_energy = 0.5 * mass * v * v
    trace = []
    steps = math.ceil(
        max(8.0, 2.5 + 1.2 * (max(0.0, hc * v0) ** 0.65)) * tau * rate
    ) + 128
    for _ in range(steps):
        x, v, peak_energy, mean = _advance(
            x, v, peak_energy, k, hc, mass, dt, sub)
        trace.append(mean)
        if x <= 0:
            return np.array(trace), v, peak_energy
    raise AssertionError("Unreleased contact")


def _advance(x, v, peak_energy, k, hc, mass, dt, sub):
    mean_force = 0.0
    for _ in range(sub):
        x += dt * v
        if x <= 0:
            break
        force = k * x ** 1.5 * max(0.0, 1.0 + hc * v)
        v -= dt * force / mass
        peak_energy = max(
            peak_energy, 0.5 * mass * v * v + 0.4 * k * x ** 2.5
        )
        mean_force += force
    return x, v, peak_energy, mean_force / sub


def _oversampling(tau):
    return 16 if tau < 8.0e-5 else 8


def _pulse_reference(events, sr, force, df, pulses, derivatives, stride, n):
    """Independent decimation of the contact pulses with scipy."""
    starts = np.floor(events[:, 0] * sr).astype(int)
    for e, (time, v, mass, k, hc, tau) in enumerate(events):
        os = _oversampling(tau)
        fine, _, _ = hc_reference(v, mass, k, hc, sr * os)
        phase = math.floor((time * sr - starts[e]) * os + 0.5)
        fine = np.pad(fine, (phase, 1))
        fir = firwin(96 * os + 1, 0.89 / os, window="blackman")
        for signal, total, dest in (
            (fine, force, pulses),
            (np.diff(fine, prepend=0) * sr * os, df, derivatives),
        ):
            dec = upfirdn(fir, signal, down=os)
            dest[e, : len(dec)] = dec
            count = min(n - starts[e], len(dec))
            total[starts[e] : starts[e] + count] += dec[:count]
    return starts


def _drive(pulses, pickup, mass, sr, starts, stride, n):
    drive = np.zeros(n)
    for e, start in enumerate(starts):
        length = min(n - start, stride)
        drive[start : start + length] += (
            pulses[e, :length] * pickup[e] / (sr * mass)
        )
    return drive


def _modal_reference(modes, count, pickup, audio, pulses, starts, stride, n,
                      sr, envelope, quad=None, listener=None,
                      listener_stride=0, *, sampled=False):
    """Damped complex pole bank with legacy or listener radiation gains."""
    for j, (hz, rt, mass, gain) in enumerate(modes):
        drive = _drive(pulses, pickup[:, j], mass, sr, starts, stride, n)
        gamma = np.log(1000.0) / rt
        pole = np.exp((-gamma + 2j * np.pi * hz) / sr)
        state = lfilter([1.0], [1.0, -pole], drive / envelope) * envelope
        # p(t) = Re(g) * v(t) + Im(g) * a(t)/omega with
        # v = re - q*im and a/omega = -2*q*re - (1 - q^2)*im.
        q = gamma / (2.0 * np.pi * hz)
        velocity = state.real - q * state.imag
        accel = -2.0 * q * state.real - (1.0 - q * q) * state.imag
        real_gain, imag_gain = _radiation_gain(gain, quad, j, listener, n,
                                                listener_stride)
        if sampled:
            from receiver_reference import observe

            audio += observe(state, hz, gamma, sr, real_gain, imag_gain)
        else:
            audio += real_gain * velocity + imag_gain * accel
    return audio


def _radiation_gain(gain, quad, mode, listener, n, listener_stride):
    """Select legacy radiation or listener gains for one mode."""
    if listener is None:
        return gain, 0.0 if quad is None else quad[mode]
    return _listener_gain(listener, mode, n, listener_stride)


def _listener_index(mode, n, stride):
    """Index a scalar gain or one sample of a mode-major listener track."""
    return mode if stride == 0 else mode * n + np.arange(n)


def _listener_gain(listener, mode, n, stride):
    """Read scalar or [mode*n_samples + sample] complex listener gains."""
    real, imag = listener
    index = _listener_index(mode, n, stride)
    return (0.0 if real is None else real[index],
            0.0 if imag is None else imag[index])


class ReferenceSymbol:
    """Same C ABI, independently decimated with scipy and damped poles."""

    @staticmethod
    def _reference_prepare_impact_pulses(
        events, ne, sr, pulses, derivatives, stride, n,
    ):
        assert events.shape == (ne, 6)
        assert pulses.shape == derivatives.shape == (ne, stride)
        force, df = np.zeros(n), np.zeros(n)
        _pulse_reference(events, sr, force, df, pulses, derivatives,
                         stride, n)
        return 0

    def _reference_impacts(
        self, modes_a, na, pickup_a, modes_b, nb, pickup_b, events, ne,
        seating, sr, audio, force, df, pulses, derivatives, stride, n,
    ):
        assert events.shape == (ne, 6)
        assert pulses.shape == derivatives.shape == (ne, stride)
        starts = _pulse_reference(events, sr, force, df, pulses, derivatives,
                                  stride, n)
        envelope = np.cumprod(seating)
        for modes, count, pickup in ((modes_a, na, pickup_a),
                                     (modes_b, nb, pickup_b)):
            assert modes.shape == (count, 4)
            assert pickup.shape == (ne, count)
            _modal_reference(modes, count, pickup, audio, pulses, starts,
                             stride, n, sr, envelope, sampled=True)
        return 0

    def _reference_impacts_quad(
        self, modes_a, na, quad_a, pickup_a, modes_b, nb, quad_b, pickup_b,
        events, ne, seating, sr, audio, force, df, pulses, derivatives,
        stride, n,
    ):
        assert events.shape == (ne, 6)
        assert pulses.shape == derivatives.shape == (ne, stride)
        starts = _pulse_reference(events, sr, force, df, pulses, derivatives,
                                  stride, n)
        envelope = np.cumprod(seating)
        for modes, count, quad, pickup in (
            (modes_a, na, quad_a, pickup_a),
            (modes_b, nb, quad_b, pickup_b),
        ):
            assert modes.shape == (count, 4)
            assert pickup.shape == (ne, count)
            gains = None
            if quad is not None and bool(quad):
                gains = np.ctypeslib.as_array(quad, shape=(count,)).copy()
            _modal_reference(modes, count, pickup, audio, pulses, starts,
                             stride, n, sr, envelope, gains, sampled=True)
        return 0

    def _reference_bank_from_pulses(
        self, modes, count, quad, real, imag, listener_stride, pickup,
        events, ne, seating, sr, audio, pulses, stride, n,
    ):
        assert events.shape == (ne, 6)
        assert pulses.shape == (ne, stride)
        assert modes.shape == (count, 4)
        assert pickup.shape == (ne, count)
        starts = np.floor(events[:, 0] * sr).astype(int)
        envelope = np.cumprod(seating)
        gains = None if quad is None else np.ctypeslib.as_array(
            quad, shape=(count,)).copy()
        listener = _listener_arrays(real, imag, count, n, listener_stride)
        _modal_reference(modes, count, pickup, audio, pulses, starts,
                         stride, n, sr, envelope, gains, listener,
                         listener_stride, sampled=True)
        return 0

    def _reference_bank_from_tracks(
        self, modes, count, quad, real, imag, listener_stride, drive,
        sr, audio, n,
    ):
        listener = _listener_arrays(real, imag, count, n, listener_stride)
        gains = None if quad is None else np.ctypeslib.as_array(
            quad, shape=(count,)).copy()
        for j, (hz, rt, mass, gain) in enumerate(modes):
            gamma = np.log(1000.0) / rt
            pole = np.exp((-gamma + 2j * np.pi * hz) / sr)
            state = lfilter([1.0], [1.0, -pole], drive[j])
            q = gamma / (2.0 * np.pi * hz)
            velocity = state.real - q * state.imag
            accel = -2.0 * q * state.real - (1.0 - q * q) * state.imag
            real_gain, imag_gain = _radiation_gain(
                gain, gains, j, listener, n, listener_stride)
            audio += real_gain * velocity + imag_gain * accel
        return 0

    def _reference_bank_from_forcing(
        self, modes, count, quad, initial_q, initial_v, real, imag,
        listener_stride, forcing, sr, audio, n,
    ):
        from test_native_forced import _reference

        zeros = np.zeros(count)
        listener = _listener_arrays(real, imag, count, n, listener_stride)
        gains = None if quad is None else np.ctypeslib.as_array(
            quad, shape=(count,)).copy()
        expected, _ = _reference(
            modes, gains, zeros, zeros, zeros, forcing, sr,
            listener[0], listener[1], listener_stride)
        audio += expected
        return 0

    @property
    def sdt_pbr_run_jobs(self):
        return ReferenceJobExport(self)

    def _reference_impacts_quad_listener(
        self, modes_a, na, quad_a, lr_a, li_a, listener_stride, pickup_a,
        modes_b, nb, quad_b, lr_b, li_b, pickup_b, events, ne, seating, sr,
        audio, force, df, pulses, derivatives, stride, n,
    ):
        assert listener_stride in (0, n)
        assert events.shape == (ne, 6)
        assert pulses.shape == derivatives.shape == (ne, stride)
        starts = _pulse_reference(events, sr, force, df, pulses, derivatives,
                                  stride, n)
        envelope = np.cumprod(seating)
        for modes, count, quad, real, imag, pickup in (
            (modes_a, na, quad_a, lr_a, li_a, pickup_a),
            (modes_b, nb, quad_b, lr_b, li_b, pickup_b),
        ):
            assert modes.shape == (count, 4)
            assert pickup.shape == (ne, count)
            gains = None if quad is None else np.ctypeslib.as_array(
                quad, shape=(count,)).copy()
            listener = _listener_arrays(real, imag, count, n, listener_stride)
            _modal_reference(modes, count, pickup, audio, pulses, starts,
                             stride, n, sr, envelope, gains, listener,
                             listener_stride, sampled=True)
        return 0


class ReferenceJobExport:
    """Callable ctypes-shaped export backed by the independent oracle."""

    def __init__(self, symbol):
        self.symbol = symbol

    def __call__(self, jobs, count, options, statuses):
        from batch_reference import run_reference_jobs

        return run_reference_jobs(
            self.symbol, jobs, count, options, statuses)


def _listener_arrays(real, imag, count, n, listener_stride):
    """Copy optional listener pointers into independent reference arrays."""
    size = count if listener_stride == 0 else count * n
    if size == 0:
        return None, None
    return _copy(real, size), _copy(imag, size)


def _copy(ptr, size):
    if not ptr:
        return None
    return np.ctypeslib.as_array(ptr, shape=(size,)).copy().reshape(-1)