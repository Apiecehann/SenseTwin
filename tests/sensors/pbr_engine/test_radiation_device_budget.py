"""Resource preflight fails explicitly before host or device materialization."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics import (
    radiation_budget as budget,
    radiation_moving_geometry_warp as moving,
)
from sensetwin.sensors.audio.pbr_engine.physics.posed_geometry import (
    _TrackGeometry,
)
from sensetwin.sensors.audio.pbr_engine.physics.posed_track import pose_track
from sensetwin.sensors.audio.pbr_engine.render import forced_device


def test_fp64_bytes_sums_independent_shapes():
    assert budget.fp64_bytes((2, 3), (4,)) == 80


def test_budget_rejects_host_and_device_estimates(monkeypatch):
    monkeypatch.setattr(budget, "_HOST_GEOMETRY_BYTES", 8)
    monkeypatch.setattr(budget, "_DEVICE_BYTES", 16)
    with pytest.raises(RuntimeError, match="host geometry budget"):
        budget.Budget(host=16).checked()
    with pytest.raises(RuntimeError, match="device geometry budget"):
        budget.Budget(device=24).checked()


def test_batch_budget_rejects_combined_async_allocations(monkeypatch):
    monkeypatch.setattr(budget, "_MAX_BATCH_BYTES", 16)
    with pytest.raises(RuntimeError, match="batch budget"):
        budget.require_batch(
            [budget.Budget(device=12), budget.Budget(device=12)])


def test_moving_host_budget_does_not_materialize(monkeypatch):
    points = np.zeros((256, 3))
    times = np.arange(256) / 1000.0
    receivers = np.tile([1.0, 0.0, 0.0], (256, 1))
    track = pose_track(np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                               (2, 1)))
    geometry = _TrackGeometry(track, times, receivers, 1000.0)
    monkeypatch.setattr(budget, "_HOST_GEOMETRY_BYTES", 1)
    monkeypatch.setattr(
        moving, "_current_distance", lambda *_args: pytest.fail(
            "budget failure materialized local geometry"))
    monkeypatch.setattr(
        moving, "_bracket_arrays", lambda *_args: pytest.fail(
            "budget failure allocated bracket arrays"))
    with moving.native_batch_scope(object()):
        with pytest.raises(
                RuntimeError, match="backend=native device=cpu") as error:
            moving.moving_distance(
                points, receivers, times, lambda values: receivers.copy(),
                1000.0, geometry)
    assert "budget=" in str(error.value)


def test_forced_preflight_rejects_huge_window_without_allocation():
    class Huge:
        def __len__(self):
            return 10**9

    window = SimpleNamespace(
        host=SimpleNamespace(geometry_count=10**9),
        surface=SimpleNamespace(points=Huge()),
        bank=SimpleNamespace(frequency_hz=Huge()),
        source=SimpleNamespace(
            poses=(Huge(),),
            base=SimpleNamespace(frequencies=Huge())))
    with pytest.raises(
            RuntimeError, match="host geometry budget|batch budget"):
        forced_device._preflight([window], 10**9)
