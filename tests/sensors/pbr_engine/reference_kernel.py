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
        mean_force = 0.0
        for _ in range(sub):
            x += dt * v
            if x <= 0:
                trace.append(mean_force / sub)
                return np.array(trace), v, peak_energy
            force = k * x ** 1.5 * max(0.0, 1.0 + hc * v)
            v -= dt * force / mass
            peak_energy = max(
                peak_energy, 0.5 * mass * v * v + 0.4 * k * x ** 2.5
            )
            mean_force += force
        trace.append(mean_force / sub)
    raise AssertionError("Unreleased contact")


def _pulse_reference(events, sr, force, df, pulses, derivatives, stride, n):
    """Independent decimation of the contact pulses with scipy."""
    starts = np.floor(events[:, 0] * sr).astype(int)
    for e, (time, v, mass, k, hc, tau) in enumerate(events):
        os = 16 if tau < 8.0e-5 else 8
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
                     sr, envelope, quad=None):
    """Damped complex pole bank, optionally with the Rayleigh quadrature gain."""
    for j, (hz, rt, mass, gain) in enumerate(modes):
        drive = _drive(pulses, pickup[:, j], mass, sr, starts, stride, n)
        gamma = np.log(1000.0) / rt
        pole = np.exp((-gamma + 2j * np.pi * hz) / sr)
        state = lfilter([1.0], [1.0, -pole], drive / envelope) * envelope
        if quad is None:
            audio += gain * (
                state.real - gamma / (2 * np.pi * hz) * state.imag
            )
            continue
        # p(t) = G_re * (a(t)/omega) - G_im * v(t) with
        # v = re - q*im and a/omega = -2*q*re - (1 - q^2)*im.
        q = gamma / (2.0 * np.pi * hz)
        audio += gain * (
            -2.0 * q * state.real - (1.0 - q * q) * state.imag
        ) - quad[j] * (state.real - q * state.imag)
    return audio


class ReferenceSymbol:
    """Same C ABI, independently decimated with scipy and damped poles."""

    def sdt_pbr_render_principled_impacts(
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
                             stride, n, sr, envelope)
        return 0

    def sdt_pbr_render_principled_impacts_quad(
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
                             stride, n, sr, envelope, gains)
        return 0
