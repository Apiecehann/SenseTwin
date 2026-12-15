"""Grouped moving-distance projection and block-boundary regressions."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from test_native_moving_distance import native_batch
from sensetwin.sensors.audio.pbr_engine.physics import (
    radiation_moving_geometry_warp as moving,
    radiation_track_blocks as blocks,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.boundary_aperture import (
    BoundaryAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.posed_geometry import (
    _TrackGeometry,
)
from sensetwin.sensors.audio.pbr_engine.physics.posed_track import pose_track
from sensetwin.sensors.audio.pbr_engine.physics.radiation import SurfaceAperture
from sensetwin.sensors.audio.pbr_engine.physics.radiation_track import (
    project_aperture_track,
)


def _projection_problem():
    points = np.column_stack((
        np.linspace(-0.08, 0.08, 19), np.sin(np.arange(19)) * 0.01,
        np.zeros(19)))
    aperture = SurfaceAperture(
        points, np.linspace(0.01, 0.04, 19),
        [(180.0, 0.4), (720.0, 0.7)],
        lambda index, values: 1.0 + index * values[:, 0])
    angles = np.linspace(0.0, 0.02, 7)
    track = pose_track(np.column_stack((
        angles, 0.001 * np.sin(angles), np.zeros_like(angles),
        np.sin(angles / 2.0), np.zeros_like(angles), np.zeros_like(angles),
        np.cos(angles / 2.0))))
    times = np.linspace(-0.002, 0.002, 5)
    receivers = np.broadcast_to([0.3, -0.2, 0.8], (5, 3)).copy()
    receivers[:, 0] += np.arange(5) * 0.001
    sampler = lambda values: receivers.copy()
    geometry = _TrackGeometry(track, times, sampler(times), 1000.0)
    return aperture, receivers, sampler, geometry


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("moving_source", [False, True])
@pytest.mark.parametrize("effective", [False, True])
def test_full_projection_matches_scalar_blocks(
        native_batch, monkeypatch, wrapped, moving_source, effective):
    aperture, receivers, sampler, geometry = _projection_problem()
    if wrapped:
        aperture = BoundaryAperture(aperture, aperture)
    monkeypatch.setattr(blocks, "_MAX_NODE_BLOCK", 4)
    monkeypatch.setattr(blocks, "_MOVING_DISTANCE_GROUP", 3)
    kwargs = {"track_geometry": geometry if moving_source else None}
    if effective:
        effective_modes = np.array([[1.0, 0.5j], [0.2, 1.0]])
        kwargs["effective_modes"] = (
            np.tile(effective_modes, (1, 2)) if wrapped else effective_modes)
    with moving.native_batch_scope(native_batch):
        def scalar(_plan, points):
            return [moving.PreparedMovingDistance.distance(_plan, block)
                    for block in points]

        with monkeypatch.context() as scalar_context:
            scalar_context.setattr(
                moving.PreparedMovingDistance, "distance_many", scalar)
            expected = project_aperture_track(
                aperture, [180.0, 720.0], receivers, sampler, 1000.0,
                **kwargs)
        actual = project_aperture_track(
            aperture, [180.0, 720.0], receivers, sampler, 1000.0, **kwargs)
    np.testing.assert_array_equal(actual, expected)


class RecordingPlan:
    def __init__(self):
        self.calls = []

    def distance_many(self, points):
        self.calls.append([len(block) for block in points])
        return [None if int(block[0, 0]) == 2 else np.full(
            (len(block), 1), block[0, 0] + 1.0) for block in points]


@pytest.mark.parametrize("group", [4, 8, 16])
@pytest.mark.parametrize("node_count", [1, 15, 16, 17, 33])
def test_group_boundaries_preserve_block_order(monkeypatch, group, node_count):
    monkeypatch.setattr(blocks, "_MOVING_DISTANCE_GROUP", group)
    seen = []
    monkeypatch.setattr(
        blocks, "_accumulate_nodes",
        lambda surface, _frequencies, part, _out: seen.append(
            (surface.points[:, 0].tolist(), part[:, 0].tolist())))
    points = np.arange(node_count, dtype=float)[:, None]
    surface = SimpleNamespace(
        points=points, weights=np.ones(node_count),
        modes=np.ones((1, node_count)), prefactor=1.0)
    plan = RecordingPlan()
    out = np.zeros((1, 1), dtype=complex)
    blocks.accumulate_blocks(
        surface, np.array([200.0]), surface.modes, out, plan, 2,
        lambda _points: pytest.fail("scalar path used"),
        lambda block: np.full((len(block), 1), -1.0))
    block_count = (node_count + 1) // 2
    expected_sizes = [min(2, node_count - start)
                      for start in range(0, node_count, 2)]
    assert [size for call in plan.calls for size in call] == expected_sizes
    assert len(plan.calls) == (block_count + group - 1) // group
    assert [first for first, _part in seen] == [
        [float(index) for index in range(start, min(start + 2, node_count))]
        for start in range(0, node_count, 2)]
    assert [part for _first, part in seen] == [
        [-1.0] * size if start == 2 else [float(start + 1)] * size
        for start, size in zip(range(0, node_count, 2), expected_sizes)]


def test_static_path_keeps_per_block_dispatch(monkeypatch):
    calls = []
    monkeypatch.setattr(
        blocks, "_accumulate_nodes", lambda *_args: None)
    surface = SimpleNamespace(
        points=np.arange(10, dtype=float)[:, None], weights=np.ones(10),
        modes=np.ones((1, 10)), prefactor=1.0)
    blocks.accumulate_blocks(
        surface, np.array([200.0]), surface.modes,
        np.zeros((1, 1), dtype=complex), None, 2,
        lambda points: calls.append(len(points)) or np.ones((len(points), 1)),
        None)
    assert calls == [2] * 5
