"""Measured pre-loads derive average wrenches from windowed impulses."""
from __future__ import annotations

import math

import pytest

from sensetwin.sensors.audio.pbr_engine.core.contact_force import (
    MeasuredContactPreload,
    MeasuredPreloadError,
)


def _preload(**changes):
    values = dict(
        port_a="bench.p0", port_b="A.p0", position_m=(0.0, 0.0, 0.0),
        normal=(0.0, 0.0, -1.0), impulse_ns=(0.0, 0.0, -2.0),
        torque_impulse_nms=(0.0, 0.0, 0.0), duration_s=0.001,
        window_start_s=0.0, window_end_s=0.001,
    )
    values.update(changes)
    return MeasuredContactPreload(**values)


def test_average_force_and_friction_come_from_the_same_window():
    value = _preload(impulse_ns=(1.0, 0.0, -2.0))
    assert value.force_n == pytest.approx((1000.0, 0.0, -2000.0))
    assert value.normal_force_n == pytest.approx(2000.0)
    assert value.friction_force_n == pytest.approx((1000.0, 0.0, 0.0))


def test_a_one_substep_pulse_is_not_low_pass_smoothed():
    value = _preload(impulse_ns=(0.0, 0.0, -1.0))
    assert value.duration_s == 0.001
    assert value.normal_force_n == pytest.approx(1000.0)


def test_torque_impulse_is_referred_to_the_group_origin():
    value = _preload(torque_impulse_nms=(1.0, 2.0, 3.0))
    assert value.torque_nm == pytest.approx((1000.0, 2000.0, 3000.0))


@pytest.mark.parametrize("changes", [
    {"normal": (0.0, 0.0, 0.0)},
    {"normal": (0.0, 0.0, -2.0)},
    {"duration_s": 0.0},
    {"window_end_s": 0.0},
    {"window_end_s": 0.002},
    {"impulse_ns": (math.nan, 0.0, 0.0)},
])
def test_invalid_measurements_are_rejected(changes):
    with pytest.raises(MeasuredPreloadError):
        _preload(**changes)
