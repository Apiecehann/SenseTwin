"""Measured core increments survive automatic source projection."""
from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.automatic_contact_apply import (
    StreamingApplyTransformer,
)
from sensetwin.sensors.audio.automatic_contact_point_binding import bind_window
from sensetwin.sensors.audio.automatic_contact_points import (
    POINT_IDS, POINT_VECTORS,
)
from sensetwin.sensors.audio.automatic_contact_stream import ContactWindow
from sensetwin.sensors.audio.newton_contact import GroupFrame
from sensetwin.sensors.audio.online_pbr import _rebase
from sensetwin.sensors.audio.pbr_engine.render.point_wrench import (
    original_rows,
)
from tests.sensors.audio.test_automatic_contact_v5_stream_apply import (
    ContactReader, ObservationReader, Sink,
)
from tests.sensors.audio.test_replay_intervals import (
    Probe, SHAPES, _archive, _captures, _control, _live, replay_features,
)


def test_online_and_archive_keep_absolute_inputs(tmp_path, monkeypatch):
    observed = []
    render = Probe.render_stream_window

    def record(self, scene):
        binding, = scene.point_bindings
        observed.append(binding)
        return render(self, scene)

    monkeypatch.setattr(Probe, "render_stream_window", record)
    rows = [_control(row) for row in _captures(3)]
    _live(rows, np.float32)
    live = tuple(observed)
    observed.clear()
    paths = _archive(tmp_path, rows)
    list(replay_features(*paths, SHAPES, renderer=Probe(np.float32)))
    assert len(live) == len(observed) == 3
    for current, replay in zip(live, observed, strict=True):
        assert current.context == replay.context
        assert current.original_rows == replay.original_rows
        assert current.clock == replay.clock
        assert set(current.columns) == set(replay.columns)


def _captures_with_points():
    return tuple(_rebase(_control(row), 10) for row in _captures(4))


def _apply(batches, frame=None):
    windows = (
        ContactWindow(0, 2, 0, 4, batches, 0),
        ContactWindow(2, 4, 0, 4, batches, 1),
    )
    reader = ContactReader(windows)
    reader.manifest["policy"] = replace(
        reader.manifest["policy"], group_frame=frame)
    reader.manifest["point_stream"] = 2
    transformer = StreamingApplyTransformer(
        ObservationReader(), reader, Sink(), Sink())
    return tuple(w.observation for w in transformer.iter_windows())


def test_frame_snapshot_survives_configuration_change():
    origin = [0., 0., 0.]
    rotation = np.eye(3).tolist()
    frame = GroupFrame(origin, rotation)
    first, _ = _apply(_captures_with_points(), frame)
    origin[0] = rotation[0][0] = 5.
    frozen = first.point_bindings[0].context.policy.group_frame
    assert frozen.point((1., 2., 3.)) == (1., 2., 3.)


def test_grouped_overlap_binds_core_once_on_session_clock():
    batches = _captures_with_points()
    first, last = _apply(batches)
    assert first.contact_points is last.contact_points is None
    a, b = first.point_bindings
    c, d = last.point_bindings
    assert [item.sample_index for item in (a, b, c, d)] == list(range(4))
    assert c.clock[0].start_s == pytest.approx(.02)
    assert c.clock[-1].end_s == pytest.approx(.03)
    assert c.clock[0].points[0].owner == c.rows[0]
    assert c.clock[0].points[0].status == "active"
    rows = original_rows(c, c.original_rows)
    row = rows[c.rows[0]]
    assert row.sample_time_s == pytest.approx(.02)
    assert row.shape_pairs == ((0, 1),)
    assert (row.port_a, row.port_b) == ("A.face.p", "B.face.p")
    batches[2].shape_body.clear()
    assert c.context.shape_body[0] == 10
    with pytest.raises(TypeError):
        c.context.registry.shape_members[0] = "B"
    with pytest.raises(ValueError, match="combine"):
        replace(first, contact_points=object(),
                friction_sources=first.friction_sources[:1])


def _silent(batch):
    points = dict(batch.contact_points)
    for name in POINT_IDS + POINT_VECTORS:
        points[name] = points[name][:0]
    points["point_count"] = np.zeros(6, np.int32)
    points["captured_counts"] = points["point_count"].copy()
    pairs = {k: a[:0] for k, a in batch.substep_forces.items()}
    return replace(batch, pair_summaries=(), pair_impact_runs=(),
                   contact_points=points, substep_forces=pairs)


def test_silent_clock_and_gap_survive_without_projected_sources():
    a, b, c, d = _captures_with_points()
    _, last = _apply((a, b, _silent(c), _silent(d)))
    assert not last.friction_sources
    silent, end = last.point_bindings
    assert len(silent.clock) == len(end.clock) == 6
    assert all(not step.points for step in silent.clock)
    assert silent.rows and not silent.rows[0].occupied
    assert original_rows(silent, silent.original_rows)
    assert end.context.registry == silent.context.registry


def test_clock_and_body_mismatches_fail_application():
    batches = _captures_with_points()
    points = batches[0].contact_points
    points["substep_time_s"][0] += .0001
    with pytest.raises(ValueError, match="clock"):
        _apply(batches)
    batches = _captures_with_points()
    batches[0].contact_points["body1"][0] += 1
    with pytest.raises(ValueError, match="shape and body"):
        _apply(batches)


def test_declared_or_partial_point_stream_requires_every_increment():
    first, second, *_ = _captures_with_points()
    missing = replace(second, contact_points=None)
    assert bind_window((missing,), (), {}) == ()
    with pytest.raises(ValueError, match="recapture"):
        bind_window((missing,), (), {"point_stream": 2})
    with pytest.raises(ValueError, match="recapture"):
        bind_window((first, missing), (), {})


def test_quiet_window_uses_previous_sequence_without_count_copy():
    a, b, c, d = _captures_with_points()
    c, d = _silent(c), _silent(d)
    for batch in (c, d):
        del batch.contact_points["captured_counts"]
    c = replace(c, capture_sequence=b.capture_sequence + 6)
    d = replace(d, capture_sequence=c.capture_sequence + 6)
    c.contact_points["sequence"].fill(c.capture_sequence)
    d.contact_points["sequence"].fill(d.capture_sequence)
    _, last = _apply((a, b, c, d))
    assert len(last.point_bindings) == 2
    d.contact_points["sequence"] += 1
    with pytest.raises(ValueError, match="shape"):
        _apply((a, b, c, replace(d, capture_sequence=d.capture_sequence + 1)))
