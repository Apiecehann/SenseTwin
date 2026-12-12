"""Parity and overflow checks for the vectorized pressure prefix limiter.

With nonnegative credit, sequential spending and the legacy prefix-max deficit
formula both spend cumulative cost minus the running maximum positive deficit
in exact arithmetic. Floating-point accumulation order can change rounding.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.render.pressure_budget import (
    PressureBudgetMixin,
    _budget_pressure_legacy,
    _limit_budget,
)


def _sequential_limit_budget(values, allowance):
    """Reference arithmetic over bounded blocks, never a full-array scan."""
    limited = np.zeros_like(values)
    spent = available = 0.0
    for start in range(0, len(values), 8):
        stop = min(start + 8, len(values))
        block = np.zeros(stop - start)
        block_allowance = allowance[start:stop]
        for index, (value, added) in enumerate(
                zip(values[start:stop], block_allowance)):
            available += added
            room = max(available - spent, 0.0)
            magnitude = min(abs(value), math.sqrt(room))
            block[index] = math.copysign(magnitude, value)
            spent += magnitude * magnitude
        limited[start:stop] = block
    return limited


def _assert_prefix_contract(pressure, credit, limited):
    assert np.all(np.isfinite(limited))
    nonzero = limited != 0.0
    np.testing.assert_array_equal(
        np.sign(limited[nonzero]), np.sign(pressure[nonzero]))
    with np.errstate(over="ignore"):
        spent = np.cumsum(limited**2)
        allowed = np.cumsum(credit)
    tolerance = 64 * np.finfo(float).eps * np.maximum(allowed, spent)
    assert np.all(spent <= allowed + tolerance)


@pytest.mark.parametrize("seed", range(32))
def test_vectorized_limiter_matches_sequential_random_cases(seed):
    rng = np.random.default_rng(seed)
    size = int(rng.integers(1, 130))
    pressure = rng.normal(size=size)
    credit = rng.lognormal(mean=-1.0, sigma=2.0, size=size)
    credit[rng.random(size) < 0.6] = 0.0
    pressure[rng.random(size) < 0.2] = 0.0
    expected = _sequential_limit_budget(pressure, credit)
    stable = _limit_budget(pressure, credit)
    cancellation = 8 * np.sqrt(np.finfo(float).eps * np.sum(pressure**2))
    np.testing.assert_allclose(
        stable, expected, rtol=2.0e-13, atol=cancellation)
    _assert_prefix_contract(pressure, credit, stable)
    legacy = _budget_pressure_legacy(pressure, credit)
    np.testing.assert_allclose(
        legacy, expected, rtol=2.0e-13, atol=cancellation)


@pytest.mark.parametrize(("pressure", "credit"), [
    ([0.0, 3.0, -2.0, 0.0, 5.0, 1.0, -4.0],
     [0.0, 1.0, 0.0, 4.0, 0.0, 0.0, 2.0]),
    ([4.0, 0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 9.0, 0.0]),
    ([0.0, 0.0, 2.0, -3.0, 0.0, 0.0],
     [0.0, 0.0, 0.0, 0.0, 4.0, 0.0]),
    ([1.0, -1.0, 1.0, -1.0], [0.0, 0.0, 0.0, 0.0]),
    ([1.0, 1.0, 1.0, 1.0], [0.25, 0.25, 0.25, 0.25]),
    ([1.0e-8, -2.0e-8, 3.0e-8], [1.0e-16, 0.0, 4.0e-16]),
])
def test_vectorized_limiter_matches_sequential_adversarial_cases(
        pressure, credit):
    pressure = np.asarray(pressure, dtype=float)
    credit = np.asarray(credit, dtype=float)
    expected = _sequential_limit_budget(pressure, credit)
    actual = _limit_budget(pressure, credit)
    np.testing.assert_allclose(actual, expected, rtol=2.0e-14, atol=1.0e-15)
    _assert_prefix_contract(pressure, credit, actual)
    legacy = _budget_pressure_legacy(pressure, credit)
    np.testing.assert_allclose(
        legacy, expected, rtol=2.0e-13, atol=1.0e-15)


@pytest.mark.parametrize("scale", [1.0e-150, 1.0, 1.0e150])
def test_scaled_listener_limiter_matches_sequential_extreme_scales(scale):
    pressure = scale * np.array([0.0, 2.0, -3.0, 1.0, 0.0, -1.0, 0.0])
    credit = scale * scale * np.array([0.0, 1.0, 0.0, 0.5, 2.0, 0.0, 0.0])
    expected = _sequential_limit_budget(pressure, credit)
    actual = PressureBudgetMixin._budget_pressure_scaled(pressure, credit)
    np.testing.assert_allclose(actual, expected, rtol=3.0e-13, atol=0.0)
    _assert_prefix_contract(pressure, credit, actual)


def test_scaled_listener_preserves_credit_tiny_relative_to_pressure():
    pressure = np.array([1.0e308, -1.0e308, 1.0e307])
    credit = np.array([1.0e308, 0.0, 0.0])
    actual = PressureBudgetMixin._budget_pressure_scaled(pressure, credit)
    np.testing.assert_allclose(actual, [1.0e154, 0.0, 0.0], rtol=1.0e-15)


def test_scaled_listener_limiter_trims_only_inactive_outer_prefix():
    pressure = np.array([0.0, 0.0, 2.0, -3.0, 0.0, 0.0])
    credit = np.array([0.0, 0.0, 0.0, 0.0, 4.0, 0.0])
    expected = _sequential_limit_budget(pressure, credit)
    actual = PressureBudgetMixin._budget_pressure_scaled(pressure, credit)
    np.testing.assert_allclose(actual, expected, rtol=2.0e-14, atol=0.0)
    assert actual[0] == actual[1] == actual[-1] == 0.0


@pytest.mark.parametrize(("pressure", "credit"), [
    ([1.0e308, -1.0e308, 1.0e307], [1.0e308, 0.0, 0.0]),
    ([1.0e308, -1.0e308, 1.0e307], [0.0, 0.0, 0.0]),
    ([1.0e200, -1.0e200, 1.0e199], [1.0e200, 0.0, 1.0e200]),
    ([1.0e308, 1.0e308], [1.0e-308, 1.0e-308]),
    ([1.0e-308, -2.0e-308, 3.0e-308], [1.0e308, 1.0e308, 1.0e308]),
])
def test_listener_limiter_remains_finite_at_extreme_scales(pressure, credit):
    pressure = np.asarray(pressure, dtype=float)
    credit = np.asarray(credit, dtype=float)
    actual = PressureBudgetMixin._budget_pressure_scaled(pressure, credit)
    _assert_prefix_contract(pressure, credit, actual)
    if not np.any(credit):
        np.testing.assert_array_equal(actual, np.zeros_like(pressure))
