"""Geometric and causal unit cases only."""

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench.multimodal.tin_data import tin_gap, surface_index
from sensetwin.envs.sim2real_bench.multimodal.fixture_data import check_ticks


def tin(side=0):
    return np.r_[4, side, 1, 0, -32.5 if not side else 32.5, 0, np.eye(3).ravel()]


@pytest.mark.parametrize("side", [0, 1])
def test_tin_gap_follows_facets_and_is_constant_along_vertical_axis(side):
    xy = np.array([[0, 0], [1, 14], [1, -14], [3, 0], [3, -14], [-3, 14]], float)
    gap = tin_gap(xy, tin(side))
    angle = np.pi / 20
    height = 27.5 - (27.5 - 3 * np.sin(angle)) / np.cos(angle)
    np.testing.assert_allclose(gap, [0, 0, 0, height, height, height], rtol=0, atol=1e-10)


def test_tin_contact_coverage_and_orientation():
    xy = np.array([[0.0, 0], [0, 1.0]])
    behind = tin()
    behind[1] = 1
    with pytest.raises(ValueError, match="cover"):
        tin_gap(xy, behind)
    away = tin()
    away[5] = 55
    with pytest.raises(ValueError, match="cover"):
        tin_gap(xy, away)
    reflected = tin()
    reflected[6] = -1
    with pytest.raises(ValueError, match="pose"):
        tin_gap(xy, reflected)


def test_one_tin_per_pad_and_decision():
    rows = np.array([[4, 0, 0, 0, 12.3], [4, 0, 0, 14, 9.8]])
    assert set(surface_index(np.array([tin()]), rows)) == {(4, 0)}
    with pytest.raises(ValueError):
        surface_index(np.stack((tin(), tin())), rows)
    with pytest.raises(ValueError):
        surface_index(np.array([tin(1)]), rows)


def test_tin_timestamps_follow_completed_solver_steps():
    np.testing.assert_array_equal(check_ticks("A03", np.arange(1, 5) * 40, 1200), np.arange(1, 4) / 30)
    with pytest.raises(ValueError):
        check_ticks("A03", np.arange(4) * 40, 1200)
