"""Independent numerical oracles for native physical jobs."""

import numpy as np
import pytest
from scipy.linalg import expm, solve
from scipy.optimize import nnls
from scipy.special import j1, struve

from sensetwin.sensors.audio.pbr_engine.core.numeric import numeric
from sensetwin.sensors.audio.pbr_engine.physics.exterior_bem import _solve
from sensetwin.sensors.audio.pbr_engine.physics.impact.inertia import (
    _compression,
)


def test_piston_range():
    ka = np.geomspace(.001, 9999., 512)
    actual = numeric(744, [], ka, 2*len(ka)).reshape(2, -1)
    expected = (1-j1(2*ka)/ka, struve(1, 2*ka)/ka)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)


def test_compression_active_set():
    rng = np.random.default_rng(42)
    for n in range(2, 32):
        a = rng.normal(size=(n, n))
        matrix = a.T @ a + .05*np.eye(n)
        speed = rng.random(n)
        lower = np.linalg.cholesky(matrix)
        expected, _ = nnls(lower.T, solve(lower, speed))
        actual = _compression(matrix, speed)
        np.testing.assert_allclose(actual, expected, atol=1e-11)


def test_complex_solve():
    rng = np.random.default_rng(77)
    a = rng.normal(size=(9, 9)) + 1j*rng.normal(size=(9, 9))
    b = rng.normal(size=(9, 3)) + 1j*rng.normal(size=(9, 3))
    np.testing.assert_allclose(_solve(a, b), solve(a, b), atol=1e-12)
    with pytest.raises(ValueError, match="ill-conditioned"):
        _solve(np.diag([1.]*8+[1e-7]), b)


def test_forced_step():
    a = np.array([[0., 1., 0.], [-4.e8, -80., .2], [0., 0., 0.]])
    step = a / 48000
    actual = numeric(740, [3, 1, 48000], a, 9).reshape(3, 3)
    np.testing.assert_allclose(actual, expm(step), rtol=1e-11, atol=1e-14)


@pytest.mark.parametrize("op", range(740, 752))
def test_invalid_job(op):
    with pytest.raises((RuntimeError, ValueError)):
        numeric(op, [-1], [0], 1)
