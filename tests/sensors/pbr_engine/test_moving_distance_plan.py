"""Per-surface reuse regressions for moving-distance preparation."""
from __future__ import annotations

import numpy as np
import pytest

from test_moving_geometry_warp import _problem
from sensetwin.sensors.audio.pbr_engine.physics import (
    radiation_budget as budget,
    radiation_moving_geometry_warp as moving,
)


class RecordingBatch:
    def __init__(self):
        self.calls = []

    def moving_distance(self, track, points, receivers, times, current,
                        ratios, travel, *, sample_rate, minimum_distance):
        self.calls.append((track, points, receivers, times, current,
                           ratios, travel, sample_rate, minimum_distance))
        return np.zeros_like(current)


def test_plan_reuses_receiver_and_bracket_across_blocks():
    problem = _problem()
    sampler = problem[3]
    samples = []

    def receiver_at(values):
        samples.append(values.copy())
        return sampler(values)

    batch = RecordingBatch()
    with moving.native_batch_scope(batch):
        plan = moving.prepare_moving_distance(
            problem[0], problem[1], problem[2], receiver_at, 1000.0,
            problem[4])
        assert plan is not None
        plan.distance(problem[0][:1])
        plan.distance(problem[0][1:])
    assert len(samples) == 1
    assert len(batch.calls) == 2
    assert batch.calls[0][5] is batch.calls[1][5]
    assert batch.calls[0][6] is batch.calls[1][6]


def test_plan_accepts_array_like_points():
    problem = _problem()
    batch = RecordingBatch()
    with moving.native_batch_scope(batch):
        plan = moving.prepare_moving_distance(
            problem[0], problem[1], problem[2], problem[3], 1000.0,
            problem[4])
    assert plan is not None
    actual = plan.distance(problem[0].tolist())
    assert actual.shape == (len(problem[0]), len(problem[2]))


def test_block_budget_includes_plan_resident_arrays(monkeypatch):
    problem = _problem()
    with moving.native_batch_scope(RecordingBatch()):
        plan = moving.prepare_moving_distance(
            problem[0], problem[1], problem[2], problem[3], 1000.0,
            problem[4])
    assert plan is not None
    monkeypatch.setattr(budget, "_HOST_GEOMETRY_BYTES", plan.plan_bytes)
    with pytest.raises(RuntimeError, match="host geometry budget"):
        plan.distance(problem[0])


def test_plan_fallback_matches_direct_cpu_solver():
    from sensetwin.sensors.audio.pbr_engine.physics import (
        radiation_geometry_warp,
    )

    problem = _problem()
    with moving.native_batch_scope(RecordingBatch()):
        plan = moving.prepare_moving_distance(
            problem[0], problem[1], problem[2], problem[3], 1000.0,
            problem[4])
    assert plan is not None
    actual = plan.fallback(problem[0])
    expected = radiation_geometry_warp.cpu_tracked_distance(
        *problem[:4], 1000.0, problem[4])
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)
