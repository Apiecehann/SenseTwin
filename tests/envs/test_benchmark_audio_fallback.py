"""CPU contracts for analytic rolling friction and impact audio."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench.collector_audio_fallback import (
    analytic_audio,
    analytic_waveform,
)

SR = 48000
META = SimpleNamespace(mass_kg=0.15, damping_scale=1.0)


def _inputs(*, force=0.8, activity=1.0):
    times = np.asarray((0.0, 0.2))
    return (
        times,
        np.asarray((force, force)),
        np.zeros(2),
        np.asarray((activity, activity)),
        [],
    )


def _wave(*, speeds=None, impulses=None, **levels):
    times, forces, default_speeds, activities, default_impulses = (
        _inputs(**levels)
    )
    return analytic_waveform(
        META,
        times,
        forces,
        default_speeds if speeds is None else speeds,
        activities,
        default_impulses if impulses is None else impulses,
        0.2,
        1234,
    )


def test_continuous_wave_is_independent_of_speed() -> None:
    times, forces, _, activities, _ = _inputs()
    impulses = [(0.05, 0.04, "contact")]
    speeds = np.asarray((0.0, 1.0))
    args = (
        META,
        times,
        forces,
        activities,
        impulses,
        0.2,
        1234,
    )
    slow = analytic_waveform(*args[:3], speeds, *args[3:])
    fast = analytic_waveform(*args[:3], speeds * 4.0, *args[3:])

    np.testing.assert_array_equal(slow, fast)


def test_zero_activity_without_impulses_is_silent() -> None:
    np.testing.assert_array_equal(_wave(activity=0.0), 0.0)


def test_rolling_window_has_audible_continuous_friction() -> None:
    wave = _wave(force=0.8, activity=1.0)
    rms = float(np.sqrt(np.mean(wave**2)))
    dbfs = 20.0 * np.log10(rms)

    assert 1e-3 < rms < 10.0 ** (-35.0 / 20.0)
    assert dbfs == pytest.approx(-41.94, abs=0.2)


def test_impulse_timing_and_peak_are_preserved() -> None:
    wave = _wave(force=0.0, impulses=[(0.05, 0.04, "contact")])
    start = int(round(0.05 * SR))
    length = min(int(0.18 * SR), wave.size - start)
    elapsed = np.arange(length, dtype=np.float64) / SR
    base = 780.0 / META.mass_kg**0.33
    expected = (
        0.36
        * np.exp(-18.0 * elapsed)
        * (
            0.65 * np.sin(2.0 * np.pi * base * elapsed)
            + 0.35 * np.sin(2.0 * np.pi * 2.41 * base * elapsed)
        )
    )

    np.testing.assert_array_equal(wave[:start], 0.0)
    np.testing.assert_allclose(
        wave[start : start + length], expected, rtol=0.0, atol=1e-15
    )
    np.testing.assert_array_equal(wave[start + length :], 0.0)
    assert np.argmax(expected) + start == int(np.argmax(wave))
    assert np.max(wave) == pytest.approx(np.max(expected), abs=1e-15)


def test_analytic_audio_returns_finite_causal_logmel() -> None:
    times, forces, speeds, activities, impulses = _inputs()
    args = (META, times, forces, speeds, activities)
    full = analytic_audio(*args, [(0.1, 0.04, "contact")], 0.2, 6, 1234)
    before = analytic_audio(*args, [], 0.2, 6, 1234)

    assert full.shape == (6, 64, 16, 1)
    assert np.isfinite(full).all()
    np.testing.assert_array_equal(full[:1], before[:1])
    assert not np.array_equal(full[1:], before[1:])
