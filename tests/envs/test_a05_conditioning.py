"""Decimal conditioning and tuning measurements on the ringing A05."""

import numpy as np
import pytest
from scipy.linalg import cholesky, solve_triangular

from sensetwin.sensors.audio.pbr_engine.core.constants import SR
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


def midpoint(bridge):
    """Independent conditioning probe for the unscaled midpoint equations."""
    mesh = bridge.mesh
    n, m = mesh.ndof, mesh.modes
    inertia = 2 * mesh.mass * SR
    matrix = np.diag(inertia + mesh.drag) + mesh.k[:n, :n] / (2 * SR)
    matrix += mesh.resistance
    rhs = inertia * bridge.v - mesh.k[:n] @ bridge.q
    for load in bridge.loads:
        bias, impedance = load.state.reaction(1 / SR)
        rhs[:m] -= load.trace.T @ bias
        matrix[:m, :m] += load.trace.T @ impedance @ load.trace
    return matrix, rhs


def test_midpoint_conditioning(ringing):
    session, _, _ = ringing
    b = session._state.bridge
    matrix, rhs = midpoint(b)
    scale = np.ones(b.mesh.ndof)
    scale[:b.mesh.modes] = 100.
    balanced = matrix / scale[:, None] / scale
    assert np.linalg.cond(matrix) > 1e5
    assert np.linalg.cond(balanced) < 11
    lower = scale[:, None] * np.linalg.cholesky(balanced)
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


# Hold the original experiment's physical stroke fixed across gear changes.
STROKE_M = .05 * .644716589169079 * .337 / 889.510543937414


def test_fp32_origin_sensitivity(ringing):
    session, _, tips = ringing
    nuts = np.linspace(0., STROKE_M, len(tips) + 1)[1:, None]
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


def test_fp32_geared_endpoint(ringing):
    session, nuts, tips = ringing
    block = session.replay(session.position, nuts, tips)
    effort = forces(block)
    local = quantized_steps(nuts[:, 0], 0., 1e-6)
    assert np.all(local > 0)
    rounded = float(np.float32(nuts[-1, 0] / 1e-6)) * 1e-6
    endpoint = rounded - nuts[-1, 0]
    expected = effort[-1] * endpoint
    total = effort @ local - block.audit().actuator_j
    assert abs(total) == pytest.approx(1.407e-11, rel=.001, abs=0)
    assert abs(total - expected) < 1e-13
    local[-1] -= endpoint
    assert abs(effort @ local - block.audit().actuator_j) < 1e-11
