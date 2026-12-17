"""Per-surface reuse regressions for moving-distance preparation."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from test_moving_geometry_warp import _problem
from sensetwin.sensors.audio.pbr_engine.physics import (
    radiation_budget as budget,
    radiation_moving_geometry_warp as moving,
    radiation_track, radiation_track_blocks,
)


class RecordingBatch:
    def __init__(self):
        self.calls = []

    def moving_distance(self, track, points, receivers, times, current,
                        ratios, travel, *, sample_rate, minimum_distance):
        self.calls.append((track, points, receivers, times, current,
                           ratios, travel, sample_rate, minimum_distance))
        return np.zeros_like(current)

    def moving_distances(self, requests, *, sample_rate, minimum_distance):
        return [self.moving_distance(
            *request, sample_rate=sample_rate,
            minimum_distance=minimum_distance) for request in requests]


class MixedBatch(RecordingBatch):
    def moving_distance(self, *args, **kwargs):
        result = super().moving_distance(*args, **kwargs)
        return None if len(self.calls) == 1 else result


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


def test_accumulate_rejects_native_block_failure_without_cpu(monkeypatch):
    problem = _problem()
    points = np.vstack((problem[0], problem[0] + 0.01))
    surface = SimpleNamespace(
        points=points, weights=np.ones(len(points)),
        modes=np.ones((2, len(points))), prefactor=1.0)
    sampler = problem[3]
    samples = []

    def receiver_at(values):
        samples.append(values.copy())
        return sampler(values)

    fallbacks = []
    monkeypatch.setattr(radiation_track_blocks, "_MAX_NODE_BLOCK", 2)
    monkeypatch.setattr(
        radiation_track_blocks, "_accumulate_nodes", lambda *_a: None)
    monkeypatch.setattr(
        moving.PreparedMovingDistance, "fallback",
        lambda _self, block: fallbacks.append(block) or np.zeros(
            (len(block), len(problem[2]))))
    batch = MixedBatch()
    out = np.zeros((2, len(problem[2])), dtype=complex)
    with moving.native_batch_scope(batch):
        with pytest.raises(RuntimeError, match="backend=native device=cpu"):
            radiation_track._accumulate(
                surface, np.array([200.0, 500.0]), problem[1], problem[2],
                receiver_at, 1000.0, out, problem[4])
    assert len(samples) == 1
    assert len(batch.calls) == 2
    assert not fallbacks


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


def test_plan_fallback_applies_minimum_distance():
    from sensetwin.sensors.audio.pbr_engine.physics import (
        radiation_geometry_warp,
    )

    problem = _problem()
    with moving.native_batch_scope(RecordingBatch()):
        plan = moving.prepare_moving_distance(
            problem[0], problem[1], problem[2], problem[3], 1000.0,
            problem[4], minimum_distance=2.0)
    assert plan is not None
    actual = plan.fallback(problem[0])
    expected = radiation_geometry_warp.cpu_tracked_distance(
        *problem[:4], 1000.0, problem[4], minimum_distance=2.0)
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)
    assert np.all(actual >= 2.0)


def test_dispatch_explicit_numpy_applies_minimum_distance():
    from sensetwin.sensors.audio.pbr_engine.physics import (
        radiation_geometry_warp,
    )

    problem = _problem()
    actual = moving.dispatch_moving_distance(
        *problem[:4], 1000.0, problem[4], minimum_distance=2.0,
        backend="numpy")
    expected = radiation_geometry_warp.cpu_tracked_distance(
        *problem[:4], 1000.0, problem[4], minimum_distance=2.0)
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)
    assert np.all(actual >= 2.0)


def test_posed_plan_fallback_matches_base_cpu():
    from test_moving_geometry_nested import _nested_problem
    from sensetwin.sensors.audio.pbr_engine.physics import (
        radiation_geometry_warp,
    )

    base, nested = _nested_problem()
    with moving.native_batch_scope(RecordingBatch()):
        plan = moving.prepare_moving_distance(
            *nested[:4], 1000.0, nested[4])
    assert plan is not None
    actual = plan.fallback(nested[0])
    expected = radiation_geometry_warp.cpu_tracked_distance(
        *base[:4], 1000.0, base[4])
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)
