"""Check the A05 policy comparison, including near-zero entry errors."""

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench.empirical_a05 import settled
from tests.envs.port_accuracy import (
    DIAGNOSTICS, SR, diagnostics, errors, partitions, passed,
)


def test_projected_error():
    diff = np.zeros((2, 7))
    diff[:, 2:5] = [[-1, 0, 4], [-1, 3, 0]]
    diff[:, 1] = [-4e-15, 1e-15]
    actual = errors(diff, np.array([1., 0., 0.]))
    np.testing.assert_allclose(actual, [2/SR, 5/SR, 3e-15], atol=0)


def test_edges():
    signal = np.zeros((2000, 7))
    signal[900:1000, 3] = 1.
    stops = partitions(signal, (1499, 227), True)
    assert 0 < stops[0] < stops[-1] == 2000
    for edge in (900, 1000):
        assert set(range(edge-2, edge+4)).issubset(stops)


def test_attempts():
    stats = np.zeros((5, len(DIAGNOSTICS)))
    stats[:, 4] = 10
    assert diagnostics(stats)["fallback_rate"] is None
    stats[:2, 1] = [12, 40]
    stats[:2, 9] = [1, 2]
    stats[1, 13] = 1
    stats[1, 2:4] = [1, 7]
    counts = diagnostics(stats)
    assert counts["fallback_runs"] == [(1, 1)]
    assert counts["fallback_reasons"]["refresh_limit"] == 1
    assert counts["fallback_rate"] == .5
    assert counts["fallback_time_fraction"] == .14


def test_recovery_runs():
    stats = np.zeros((6, len(DIAGNOSTICS)))
    stats[:, 4] = 10
    stats[:, 2:4] = [1, 5]
    stats[2, 11] = 1
    hits = [0, 1, 3, 4, 5]
    stats[hits, 1] = 40
    stats[hits, 9] = 1
    stats[hits, [12, 13, 14, 13, 12]] = 1
    counts = diagnostics(stats)
    assert counts["forced"] == 1
    assert counts["fallback_rate"] == 1.
    assert counts["fallback_runs"] == [(0, 2), (3, 3)]
    assert counts["longest_fallback_run"] == 3
    assert counts["fallback_reasons"] == {
        "port_limit": 2, "refresh_limit": 2, "endpoint_residual": 1,
    }
    assert counts["fallback_total_ns"] == 25


def test_limits():
    result = dict(
        pressure=dict(relative_l2=.001, phase_delta_rad=[-.001]*4),
        audit=dict(blocks=220), work_relative_errors=[.00001]*4,
        release_delta_samples=[0]*4,
    )
    assert passed(result)
    result["pressure"]["phase_delta_rad"][-1] -= 1e-12
    assert not passed(result)


@pytest.mark.parametrize("policy", ["A", "B"])
def test_grazing_and_crossing(policy):
    model = settled(50., sympathetic=True)
    r = model.pick.radius_m
    outer = np.array([1.000001*r, 0., 0.])
    stream = model.recorder(outer)._live.enable_response(policy, True)
    nuts = np.zeros((1, 2))
    with pytest.raises(ValueError, match="crossing.*index 0"):
        stream.render(0, nuts, [-outer])
    assert stream.position == 0
    end = [.999999*r, 0., 0.]
    steps = stream.render(0, nuts, [end]).intervals
    assert steps.diagnostics[0, 5] == 1
    assert steps.diagnostics[0, 6] == int(policy == "B")
    assert np.linalg.norm(steps[0].pick_force_n) > 0
