"""Transactional multi-request moving-distance dispatch regressions."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from test_native_moving_distance import _native_inputs, _problem, native_batch
from sensetwin.sensors.audio.pbr_engine.physics import (
    radiation_moving_geometry_warp as moving,
)


class CountingBatch:
    def __init__(self, native):
        self.native = native
        self.calls = []

    def moving_distances(self, requests, **kwargs):
        self.calls.append(len(requests))
        return self.native.moving_distances(requests, **kwargs)

    def moving_distance(self, *args, **kwargs):
        self.calls.append(1)
        return self.native.moving_distance(*args, **kwargs)


def test_multi_job_results_equal_individual_jobs(native_batch):
    problems = [_problem(), _problem(nested=True), _problem()]
    requests = [_native_inputs(problem) for problem in problems]
    expected = [native_batch.moving_distance(
        *request, sample_rate=1000.0) for request in requests]
    counted = CountingBatch(native_batch)
    actual = counted.moving_distances(requests, sample_rate=1000.0)
    assert counted.calls == [3]
    for result, wanted in zip(actual, expected):
        np.testing.assert_array_equal(result, wanted)


def test_mixed_invalid_flags_preserve_other_requests(native_batch):
    requests = [_native_inputs(_problem()) for _ in range(3)]
    requests[1][4][0, 0] = 0.0
    results = native_batch.moving_distances(requests, sample_rate=1000.0)
    assert results[1] is None
    assert np.all(np.isfinite(results[0])) and np.all(results[0] > 0.0)
    assert np.all(np.isfinite(results[2])) and np.all(results[2] > 0.0)


def test_invalid_later_request_prevents_native_dispatch(native_batch):
    requests = [_native_inputs(_problem()) for _ in range(2)]
    requests[1] = requests[1][:4] + (np.zeros((1, 4)),) + requests[1][5:]
    calls = []
    native_batch.run = lambda jobs: calls.append(len(jobs))
    with pytest.raises(ValueError, match="Invalid moving-distance"):
        native_batch.moving_distances(requests, sample_rate=1000.0)
    assert calls == []


def test_empty_requests_do_not_dispatch(native_batch, monkeypatch):
    monkeypatch.setattr(native_batch, "run", lambda _jobs: pytest.fail())
    assert native_batch.moving_distances([], sample_rate=1000.0) == []


def test_prepared_distance_many_matches_scalar(native_batch):
    problem = _problem()
    blocks = [problem[0][:1], problem[0][1:], problem[0][:1] + 0.01]
    with moving.native_batch_scope(native_batch):
        plan = moving.prepare_moving_distance(
            problem[0], problem[1], problem[2], problem[3], 1000.0,
            problem[4])
    assert plan is not None
    expected = [plan.distance(points) for points in blocks]
    counted = CountingBatch(native_batch)
    plan.batch = counted
    actual = plan.distance_many(blocks)
    assert counted.calls == [3]
    for result, wanted in zip(actual, expected):
        np.testing.assert_array_equal(result, wanted)


def test_prepared_distance_many_skips_invalid_current_block(native_batch):
    problem = _problem()
    counted = CountingBatch(native_batch)
    with moving.native_batch_scope(counted):
        plan = moving.prepare_moving_distance(
            problem[0], problem[1], problem[2], problem[3], 1000.0,
            problem[4])
    assert plan is not None
    blocks = [problem[0][:1], plan.current_receiver[:1], problem[0][1:]]
    results = plan.distance_many(blocks)
    assert counted.calls == [2]
    assert results[1] is None
    assert np.all(np.isfinite(results[0]))
    assert np.all(np.isfinite(results[2]))


def test_prepared_distance_many_validates_all_before_dispatch(native_batch):
    problem = _problem()
    counted = CountingBatch(native_batch)
    with moving.native_batch_scope(counted):
        plan = moving.prepare_moving_distance(
            problem[0], problem[1], problem[2], problem[3], 1000.0,
            problem[4])
    assert plan is not None
    with pytest.raises(ValueError, match="points"):
        plan.distance_many([problem[0], np.zeros((2, 2))])
    assert counted.calls == []


def test_prepared_distance_many_checks_every_block_budget(
        native_batch, monkeypatch):
    from sensetwin.sensors.audio.pbr_engine.physics import radiation_budget

    problem = _problem()
    counted = CountingBatch(native_batch)
    with moving.native_batch_scope(counted):
        plan = moving.prepare_moving_distance(
            problem[0], problem[1], problem[2], problem[3], 1000.0,
            problem[4])
    assert plan is not None
    first, second = problem[0][:1], np.repeat(problem[0][:1], 101, axis=0)
    limit = plan.plan_bytes + moving._block_budget(first, plan.times)
    monkeypatch.setattr(radiation_budget, "_HOST_GEOMETRY_BYTES", limit)
    with pytest.raises(RuntimeError, match="host geometry budget"):
        plan.distance_many([first, second])
    assert counted.calls == []
