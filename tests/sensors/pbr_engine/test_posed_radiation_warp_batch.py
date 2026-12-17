"""Posed component projections share one packed Warp listener batch."""
from __future__ import annotations

import numpy as np
import pytest

from test_posed_radiation import _QZ90, _RECEIVER, _fixed, _pose, _source
from sensetwin.sensors.audio.pbr_engine.physics import (
    posed_radiation,
    posed_static_track,
    radiation_track_device,
    radiation_batch,
    radiation_warp,
)
from test_moving_geometry_warp import numpy_moving_geometry
from sensetwin.sensors.audio.pbr_engine.physics.posed_radiation import (
    PosedRadiationSource,
)


def _row_gain(row):
    return np.asarray([row[0] + 1.0j, row[0] - 1.0j])


def _track_values(pose, start, stop):
    return np.asarray([
        _row_gain(row) for row in pose[start:stop]
    ]).T


def _per_seam_reference(pose, margin, static, track):
    """The original fixed-track algorithm, retained as a test oracle."""
    out = np.zeros((2, len(pose)), dtype=complex)
    runs = posed_static_track._runs(pose)
    safe = posed_static_track._safe_runs(runs, margin, len(pose))
    for start, stop in runs:
        posed_static_track._fill_run(out, pose, static, safe, start, stop)
    unsafe = np.flatnonzero(~safe)
    groups = np.split(unsafe, np.flatnonzero(np.diff(unsafe) > 1) + 1)
    for group in groups:
        start = max(0, int(group[0]) - margin)
        stop = min(len(pose), int(group[-1]) + 1 + margin)
        out[:, start:stop] = track(start, stop)
    return out


def _scheduled_track(pose, monkeypatch, margin=3, sample_rate=1000.0):
    spans = []
    static_calls = []
    flush_calls = []
    monkeypatch.setattr(posed_static_track, "_margin", lambda *args: margin)

    def static(row):
        static_calls.append(tuple(row))
        return _row_gain(row)

    def track(start, stop):
        spans.append((start, stop))
        return _track_values(pose, start, stop)

    def record_flush():
        flush_calls.append(1)

    monkeypatch.setattr(
        posed_static_track, "flush_nodes", record_flush, raising=False)
    positions = np.zeros((len(pose), 3))
    actual = posed_static_track.fixed_component_track(
        pose, positions, None, sample_rate, object(), np.asarray([180.0]),
        static, track, 2)
    return actual, spans, static_calls, flush_calls


def _seamed_pose(count, seams):
    pose = np.tile(_pose(), (count, 1))
    for index, seam in enumerate(seams, start=1):
        pose[seam:, 0] = index
    return pose


def test_dense_seams_match_per_seam_reference_in_bounded_batches(monkeypatch):
    pose = _seamed_pose(1000, np.arange(10, 1000, 10))
    expected = _per_seam_reference(
        pose, 3, _row_gain,
        lambda start, stop: _track_values(pose, start, stop))
    actual, spans, static_calls, flush_calls = _scheduled_track(
        pose, monkeypatch)
    assert len(flush_calls) == len(spans)
    np.testing.assert_array_equal(actual, expected)
    assert len(spans) == 4
    assert all(stop - start <= 250 for start, stop in spans)
    assert len(static_calls) == 2


def test_sparse_seams_do_not_materialize_the_full_clip(monkeypatch):
    pose = _seamed_pose(1000, [100, 900])
    expected = _per_seam_reference(
        pose, 3, _row_gain,
        lambda start, stop: _track_values(pose, start, stop))
    actual, spans, static_calls, flush_calls = _scheduled_track(
        pose, monkeypatch)
    assert len(flush_calls) == len(spans)
    np.testing.assert_array_equal(actual, expected)
    assert spans == [(94, 106), (894, 906)]
    assert len(static_calls) == 3


def test_oversized_seam_neighborhood_is_split_at_the_budget(monkeypatch):
    pose = _seamed_pose(800, [400])
    expected = _per_seam_reference(
        pose, 140, _row_gain,
        lambda start, stop: _track_values(pose, start, stop))
    actual, spans, static_calls, flush_calls = _scheduled_track(
        pose, monkeypatch, margin=140)
    assert len(flush_calls) == len(spans)
    np.testing.assert_array_equal(actual, expected)
    assert len(spans) == 3
    assert all(stop - start <= 250 for start, stop in spans)
    assert len(static_calls) == 2


def test_high_sample_rate_also_has_an_absolute_span_cap():
    groups = [np.asarray([index]) for index in range(10, 25_000, 10)]
    batches = list(posed_static_track._seam_batches(
        groups, 3, 25_000, 96_000.0))
    assert len(batches) == 3
    assert all(stop - start <= 12_000 for start, stop in batches)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_varied_seam_layouts_match_per_seam_reference(monkeypatch, seed):
    random = np.random.default_rng(seed)
    seams = np.sort(random.choice(np.arange(1, 500), 40, replace=False))
    pose = _seamed_pose(500, seams)
    margin = 1 + seed * 9
    expected = _per_seam_reference(
        pose, margin, _row_gain,
        lambda start, stop: _track_values(pose, start, stop))
    actual, spans, _static_calls, flush_calls = _scheduled_track(
        pose, monkeypatch, margin=margin)
    assert len(flush_calls) == len(spans)
    np.testing.assert_array_equal(actual, expected)
    assert all(stop - start <= 250 for start, stop in spans)


def _reference_seams(out, pose, positions, receiver_at, sample_rate, runs,
                     safe, margin, track):
    covered = np.zeros(len(pose), dtype=bool)
    unsafe = np.flatnonzero(~safe)
    groups = np.split(unsafe, np.flatnonzero(np.diff(unsafe) > 1) + 1)
    for group in groups:
        start = max(0, int(group[0]) - margin)
        stop = min(len(pose), int(group[-1]) + 1 + margin)
        out[:, start:stop] = track(start, stop)
        covered[start:stop] = True
    return covered


def test_projection_matches_per_seam_reference_with_bounded_spans(monkeypatch):
    monkeypatch.setattr(radiation_warp, "_MIN_GPU_ELEMENTS", 10**30)
    count = 120
    poses = _seamed_pose(count, np.arange(12, count, 12))
    poses[:, 0] *= 0.001
    receivers = np.tile(_RECEIVER, (count, 1))
    source = PosedRadiationSource(_source(), poses)
    monkeypatch.setattr(posed_static_track, "_MAX_TRACK_SECONDS", 0.036)
    with monkeypatch.context() as reference:
        reference.setattr(
            posed_static_track, "_fill_seams", _reference_seams)
        with numpy_moving_geometry():
            expected = source.gain_track(receivers, _fixed(_RECEIVER), 1000.0)
    spans = []
    original = posed_radiation._track_component

    def captured(*args):
        spans.append(args[-1])
        return original(*args)

    monkeypatch.setattr(posed_radiation, "_track_component", captured)
    with numpy_moving_geometry():
        actual = source.gain_track(receivers, _fixed(_RECEIVER), 1000.0)
    np.testing.assert_allclose(actual, expected, rtol=2.0e-13, atol=2.0e-14)
    assert len(spans) == 4
    assert all(stop - start <= 36 for start, stop in spans)


@pytest.fixture
def cuda_runtime():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    warp = pytest.importorskip("warp")
    if warp.get_cuda_device_count() < 1:
        pytest.skip("Warp has no CUDA device")
    return torch, warp


def test_component_tracks_pack_tasks_and_match_cpu(cuda_runtime, monkeypatch):
    monkeypatch.setattr(radiation_track_device, "project_moving_surface",
                        lambda *args, **kwargs: None)
    first = _source(blocks=(np.eye(2),), amplitudes=(np.zeros(2),))
    second = _source(blocks=(2.0 * np.eye(2),), amplitudes=(np.zeros(2),))
    base = _source(
        apertures=(first.apertures[0], second.apertures[0]),
        blocks=(first.blocks[0], second.blocks[0]),
        amplitudes=(np.zeros(2), np.zeros(2)))
    count = 8
    times = np.arange(count) / 1000.0
    first_pose = np.tile(_pose((0.01, 0.0, 0.0), _QZ90), (count, 1))
    second_pose = np.tile(_pose((0.0, 0.02, 0.0)), (count, 1))
    source = PosedRadiationSource(base, (first_pose, second_pose))
    receivers = np.broadcast_to(_RECEIVER, (count, 3)).copy()
    receivers[:, 0] += times

    def receiver_at(values):
        values = np.asarray(values)
        return np.column_stack((
            _RECEIVER[0] + values, np.full_like(values, _RECEIVER[1]),
            np.full_like(values, _RECEIVER[2])))

    load_runtime = radiation_warp._load_runtime
    monkeypatch.setattr(radiation_warp, "_MIN_GPU_ELEMENTS", 10**30)
    expected = source.gain_track(receivers, receiver_at, 1000.0)
    monkeypatch.setattr(radiation_warp, "_MIN_GPU_ELEMENTS", 0)
    batch_sizes = []
    original = radiation_batch.execute_window

    def capture(tasks, **kwargs):
        batch_sizes.append(len(tasks))
        return original(tasks, **kwargs)

    monkeypatch.setattr(radiation_warp, "_MIN_GPU_ELEMENTS", 0)
    monkeypatch.setattr(radiation_batch, "execute_window", capture)
    actual = source.gain_track(receivers, receiver_at, 1000.0)
    assert batch_sizes == [2]
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)
