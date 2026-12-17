"""Component cache dispatch for fixed, mixed and moving radiation geometry."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from test_posed_radiation import _RECEIVER, _fixed, _pose, _source
from test_moving_geometry_warp import numpy_moving_geometry
from sensetwin.sensors.audio.pbr_engine.physics import (
    posed_radiation, radiation_batch, radiation_cache,
)
from sensetwin.sensors.audio.pbr_engine.physics.posed_radiation import (
    PosedRadiationSource,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation_cache import (
    ComponentRadiationCache,
)


@pytest.fixture(autouse=True)
def explicit_numpy_geometry(monkeypatch):
    original = radiation_batch.execute_window
    monkeypatch.setattr(
        radiation_batch, "execute_window",
        lambda tasks, **kwargs: original(tasks, backend="numpy"))
    with numpy_moving_geometry():
        yield


def test_fixed_component_cache_matches_direct_track_projection():
    base = _source()
    poses = np.tile(_pose(), (8, 1))
    receivers = np.tile(_RECEIVER, (8, 1))
    expected = PosedRadiationSource(base, poses).gain_track(
        receivers, _fixed(_RECEIVER), 1000.0)
    cache = ComponentRadiationCache()
    actual = PosedRadiationSource(base, poses, cache).gain_track(
        receivers, _fixed(_RECEIVER), 1000.0)
    np.testing.assert_allclose(actual, expected, rtol=1.0e-14, atol=1.0e-15)
    assert cache.stats == {"hits": 0, "misses": 1, "entries": 1}


def test_mixed_group_only_projects_the_moving_component_track(monkeypatch):
    first = _source(blocks=(np.asarray([[1.0, 0.0]]),))
    second = _source(blocks=(np.asarray([[0.0, 1.0]]),))
    base = _source(
        apertures=(first.apertures[0], second.apertures[0]),
        blocks=(first.blocks[0], second.blocks[0]),
    )
    fixed = np.tile(_pose(), (6, 1))
    moving = fixed.copy()
    moving[:, 0] = 0.01 * np.arange(6)
    poses = (fixed, moving)
    receivers = np.tile(_RECEIVER, (6, 1))
    expected = PosedRadiationSource(base, poses).gain_track(
        receivers, _fixed(_RECEIVER), 1000.0)
    calls = []
    original = posed_radiation._track_component

    def counted(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(posed_radiation, "_track_component", counted)
    cache = ComponentRadiationCache()
    actual = PosedRadiationSource(base, poses, cache).gain_track(
        receivers, _fixed(_RECEIVER), 1000.0)
    assert len(calls) == 1
    assert cache.stats["misses"] == 1
    np.testing.assert_allclose(actual, expected, rtol=1.0e-14, atol=1.0e-15)


def test_moving_receiver_keeps_track_projection_for_fixed_pose(monkeypatch):
    base = _source()
    poses = np.tile(_pose(), (6, 1))
    receivers = np.column_stack((
        _RECEIVER[0] + 0.01 * np.arange(6),
        np.full(6, _RECEIVER[1]), np.full(6, _RECEIVER[2])))

    def receiver_at(times):
        times = np.asarray(times)
        return np.stack((_RECEIVER[0] + 0.01 * times * 1000.0,
                         np.full_like(times, _RECEIVER[1]),
                         np.full_like(times, _RECEIVER[2])), axis=-1)

    calls = []
    original = posed_radiation._track_component

    def counted(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(posed_radiation, "_track_component", counted)
    PosedRadiationSource(base, poses).gain_track(
        receivers, receiver_at, 1000.0)
    assert len(calls) == 1


def test_piecewise_pose_track_matches_direct_retarded_projection():
    base = _source()
    poses = np.tile(_pose(), (300, 1))
    poses[150:, 0] = 0.01
    receivers = np.tile(_RECEIVER, (300, 1))
    expected = PosedRadiationSource(base, poses).gain_track(
        receivers, _fixed(_RECEIVER), 1000.0)
    cache = ComponentRadiationCache()
    actual = PosedRadiationSource(base, poses, cache).gain_track(
        receivers, _fixed(_RECEIVER), 1000.0)
    np.testing.assert_allclose(actual, expected, rtol=1.0e-13, atol=1.0e-14)
    assert cache.stats["misses"] == 2


def test_unique_pose_run_does_not_retain_full_projections():
    base = _source()
    poses = np.tile(_pose(), (300, 1))
    poses[:, 0] = 0.001 * np.arange(300)
    receivers = np.tile(_RECEIVER, (300, 1))
    expected = PosedRadiationSource(base, poses).gain_track(
        receivers, _fixed(_RECEIVER), 1000.0)
    cache = ComponentRadiationCache(max_entries=2)
    actual = PosedRadiationSource(base, poses, cache).gain_track(
        receivers, _fixed(_RECEIVER), 1000.0)
    np.testing.assert_allclose(actual, expected, rtol=1.0e-14, atol=1.0e-15)
    assert cache.stats == {"hits": 0, "misses": 0, "entries": 0}


def test_component_key_reuses_field_across_compiled_sources(monkeypatch):
    first = replace(_source(), component_keys=("part",))
    second = replace(_source(blocks=(2.0 * np.ones((1, 2)),)),
                     component_keys=("part",))
    calls = []
    original = radiation_cache.project_aperture

    def counted(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(radiation_cache, "project_aperture", counted)
    cache = ComponentRadiationCache()
    pose = _pose()[None, :]
    first_gain = PosedRadiationSource(first, pose, cache).gain(_RECEIVER)
    second_gain = PosedRadiationSource(second, pose, cache).gain(_RECEIVER)
    assert len(calls) == 1
    assert cache.stats == {"hits": 1, "misses": 1, "entries": 1}
    np.testing.assert_allclose(second_gain, 2.0 * first_gain)
