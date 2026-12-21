"""Decimal conditioning and tuning measurements on the ringing A05."""

import numpy as np
import pytest
from scipy.linalg import cholesky, solve_triangular

from sensetwin.sensors.audio.pbr_engine.render import native_string as ns
from sensetwin.sensors.audio.pbr_engine.render.string_archive import (
    shaft_rate,
)
from tests.envs.test_empirical_a05 import model


@pytest.fixture(scope="module")
def ringing():
    data = model(0, cents=0)
    start = np.array([0., -.002, .00065])
    session = data.recorder(start, retain=False)
    tips = np.linspace(start, start + [0., .004, 0.], 801)[1:]
    attack = session.render(0, np.zeros((800, 1)), tips)
    assert attack.audit().contact_j > 0
    assert attack.audit().balanced
    rate = shaft_rate(data.strings, data.pick, data.tension_n_rad)
    nuts = np.linspace(0., .05, 1601)[1:, None] * rate
    return session, nuts, np.tile(tips[-1], (len(nuts), 1))


def fp32_error(matrix, rhs, scale, reference):
    balanced = matrix / scale[:, None] / scale
    lower = cholesky(balanced.astype(np.float32), lower=True)
    load = (rhs / scale).astype(np.float32)
    y = solve_triangular(lower, load, lower=True)
    speed = solve_triangular(lower.T, y) / scale
    return np.linalg.norm(speed - reference) / np.linalg.norm(reference)


def test_midpoint_conditioning(ringing):
    session, _, _ = ringing
    b = session._state.bridge
    matrix, rhs = b._system(ns.DT, [0.], b._ports(ns.DT))
    scale = np.repeat([100., 1.], [4, 36])
    balanced = matrix / scale[:, None] / scale
    assert np.linalg.cond(matrix) > 1e5
    assert np.linalg.cond(balanced) < 11
    lower = ns._factor(matrix, legacy=False)
    expected = scale[:, None] * np.linalg.cholesky(balanced)
    np.testing.assert_array_equal(lower, expected)
    np.testing.assert_allclose(lower @ lower.T, matrix, rtol=1e-14,
                               atol=1e-12)
    reference = np.linalg.solve(matrix, rhs)
    for units in (np.ones_like(scale), scale):
        error = fp32_error(matrix, rhs, units, reference)
        assert 1e-10 < error < 1e-6


def forces(block):
    return np.array([s.tuning_force_n[0] for s in block.intervals])


@pytest.mark.parametrize("direction", [1, -1])
def test_active_tuning_work(ringing, direction):
    session, nuts, tips = ringing
    point = session.position
    travel = nuts * direction
    block = session.replay(point, travel, tips)
    held = session.replay(point, nuts * 0, tips)
    assert held.opening == block.opening
    assert held.audit().balanced
    assert held.audit().actuator_j == 0
    assert held.pressure_pa.any()
    assert block.pressure_pa.any()
    audit = block.audit()
    assert audit.balanced
    assert audit.contact_j == 0
    effort = forces(block)
    assert direction * np.mean(effort - forces(held)) > 0
    assert 34 < effort.min() <= effort.max() < 35
    work = effort @ np.diff(travel[:, 0], prepend=0.)
    assert work == pytest.approx(audit.actuator_j, abs=1e-17)
    assert 4e-4 < direction * work < 5e-4


def quantized_steps(travel, origin, unit):
    position = ((travel + origin) / unit).astype(np.float32)
    return np.diff(position.astype(float), prepend=origin / unit) * unit


def test_fp32_origin_sensitivity(ringing):
    session, nuts, tips = ringing
    block = session.replay(session.position, nuts, tips)
    effort = forces(block)
    work = block.audit().actuator_j
    for unit in (1., 1e-6):
        absolute = quantized_steps(nuts[:, 0], 1., unit)
        assert np.count_nonzero(absolute) < len(nuts) / 4
        assert abs(effort @ absolute - work) > 1e-7
    local = quantized_steps(nuts[:, 0], 0., 1e-6)
    assert np.all(local > 0)
    assert abs(effort @ local - work) < 1e-11
