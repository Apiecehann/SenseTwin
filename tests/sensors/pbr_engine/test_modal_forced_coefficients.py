"""CPU forced-ZOH coefficient parity with an independent matrix exponential."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import expm

from sensetwin.sensors.audio.pbr_engine.physics import (
    modal_forced_coefficients as forced,
)

_LN1000 = np.log(1000.0)


def _reference(modes, sample_rate):
    """Expm of each augmented state/constant-input system."""
    rows = []
    dt = 1.0 / sample_rate
    for hz, rt60, _, _ in modes:
        omega = 2.0 * np.pi * hz
        gamma = _LN1000 / rt60
        augmented = np.array([
            [0.0, 1.0, 0.0, 0.0],
            [-omega**2, -2.0 * gamma, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0],
        ])
        step = expm(augmented * dt)
        rows.append([*step[:2, :2].ravel(), *step[:2, 3], omega, gamma])
    return np.asarray(rows, dtype=np.float64).reshape(-1, 8)


def _mode(hz, damping, mass=2.5, gain=0.75):
    gamma = damping * 2.0 * np.pi * hz
    return [hz, _LN1000 / gamma, mass, gain]


@pytest.mark.parametrize("damping", [0.2, 1.0, 2.0])
def test_matches_independent_expm_zoh_reference(damping):
    modes = np.array([_mode(37.0, damping), _mode(211.0, damping)])
    actual = forced.forced_coefficients(modes, 48000.0)
    expected = _reference(modes, 48000.0)
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-14)
    np.testing.assert_allclose(actual[:, 4], expected[:, 4],
                               rtol=2e-11, atol=2e-13)
    np.testing.assert_allclose(actual[:, 2], -actual[:, 6]**2 * actual[:, 1],
                               rtol=0.0, atol=0.0)
    np.testing.assert_array_equal(actual[:, 5], actual[:, 1])


def test_near_critical_matches_expm_reference():
    omega = 2.0 * np.pi * 80.0
    gamma = omega * (1.0 + 32.0 * np.finfo(np.float64).eps)
    modes = np.array([[80.0, _LN1000 / gamma, 1.0, -0.5]])
    actual = forced.forced_coefficients(modes, 96000.0)
    expected = _reference(modes, 96000.0)
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-13)


@pytest.mark.parametrize("gain", [0.0, -9.0])
def test_mass_and_gain_do_not_change_zoh_coefficients(gain):
    first = forced.forced_coefficients(np.array([_mode(50.0, 0.5)]), 8000.0)
    second = forced.forced_coefficients(
        np.array([_mode(50.0, 0.5, mass=1.0e-6, gain=gain)]), 8000.0)
    np.testing.assert_array_equal(first, second)


def test_accepts_array_like_and_returns_fp64_matrix():
    modes = [[10.0, 0.5, 1.0, 1.0], [20.0, 0.7, 2.0, 0.5]]
    actual = forced.forced_coefficients(modes, sample_rate=48000)
    assert isinstance(actual, np.ndarray)
    assert actual.shape == (2, 8)
    assert actual.dtype == np.float64
    assert np.isfinite(actual).all()
    empty = forced.forced_coefficients(np.empty((0, 4)), 48000.0)
    assert empty.shape == (0, 8)


def test_mechanical_step_retains_fast_modes():
    modes = np.array([_mode(24000., .1), _mode(72000., .2)])
    actual = forced.forced_coefficients(modes, 48000.)
    np.testing.assert_allclose(actual, _reference(modes, 48000.),
                               rtol=2.e-11, atol=2.e-14)


@pytest.mark.parametrize("column,value", [
    (0, 0.0), (0, -10.0),
    (1, 0.0), (1, -0.2), (2, 0.0), (2, -1.0),
])
def test_rejects_invalid_mode_values(column, value):
    modes = np.array([_mode(100.0, 0.5)])
    modes[0, column] = value
    with pytest.raises(ValueError):
        forced.forced_coefficients(modes, 48000.0)


@pytest.mark.parametrize("sample_rate", [0.0, -48000.0, np.nan, np.inf])
def test_rejects_invalid_sample_rate(sample_rate):
    with pytest.raises(ValueError, match="sample_rate"):
        forced.forced_coefficients(np.array([_mode(100.0, 0.5)]), sample_rate)


@pytest.mark.parametrize("shape", [(4,), (1, 3), (1, 4, 1)])
def test_rejects_invalid_mode_shape(shape):
    with pytest.raises(ValueError, match=r"\(M, 4\)"):
        forced.forced_coefficients(np.ones(shape), 48000.0)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_rejects_nonfinite_modes(value):
    modes = np.array([_mode(100.0, 0.5)])
    modes[0, 2] = value
    with pytest.raises(ValueError, match="finite"):
        forced.forced_coefficients(modes, 48000.0)


def test_repeated_calls_are_bitwise_deterministic():
    modes = np.array([_mode(37.0, 0.2), _mode(80.0, 1.0),
                      _mode(211.0, 2.0)])
    first = forced.forced_coefficients(modes, 44100.0)
    second = forced.forced_coefficients(modes.copy(), 44100.0)
    assert first.tobytes() == second.tobytes()


@pytest.mark.parametrize("rt60,mass", [(1.0e-320, 1.0),
                                       (1.0e-300, 1.0),
                                       (0.2, 1.0e308)])
def test_rejects_nonfinite_derived_modal_values(rt60, mass):
    modes = np.array([[100.0, rt60, mass, 1.0]])
    with pytest.raises(ValueError, match="finite"):
        forced.forced_coefficients(modes, 48000.0)


def test_rejects_nonfinite_generated_coefficients(monkeypatch):
    packed = np.zeros(8)
    packed[0] = np.inf
    monkeypatch.setattr(forced, "_packed_coefficients", lambda *args: packed)
    with pytest.raises(ValueError, match="coefficients must be finite"):
        forced.forced_coefficients(np.array([_mode(100.0, 0.5)]), 48000.0)
