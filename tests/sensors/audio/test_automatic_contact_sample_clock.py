"""Capture grouping preserves friction timing and measured core bounds."""
import numpy as np
import pytest

from sensetwin.sensors.audio.automatic_contact_friction_sources import (
    localize_continuous_friction_sources,
)
from sensetwin.sensors.audio.automatic_contact_stream import (
    ContactBatchReader, WindowReader,
)
from sensetwin.sensors.audio.pbr_engine.core.friction_tracks import (
    resample_friction_source, resample_friction_source_active,
)
from tests.sensors.audio.test_automatic_contact_substep_friction import (
    _captures as _substep_captures, _save_capture, _write_sidecar,
)
from tests.sensors.audio.test_automatic_contact_v5_stream_apply import (
    ContactReader, ObservationReader, Sink, StreamingApplyTransformer,
    capture, motion_record,
)
from tests.sensors.pbr_engine.test_friction_source import _source


@pytest.mark.parametrize("offset", [0, 447 / 30])
def test_friction_window_uses_episode_ticks(offset):
    rate = 48000
    start = 715203 / rate
    source = _source(
        start_s=start, end_s=14.93, power_w=[1, 2, 3],
        sample_times_s=[start, 715210 / rate, 715211.25 / rate])
    local, = localize_continuous_friction_sources((source,), offset)
    base = round(offset * rate)
    count = 716641 - base
    active, first = resample_friction_source_active(local, count, rate)
    assert first + base == 715203
    assert active.n_samples == 1437
    assert list(active.power_w[6:10]) == [1, 2, 2, 3]
    full = resample_friction_source(local, count, rate)
    assert full.power_w[first - 1] == full.power_w[-1] == 0
    np.testing.assert_array_equal(full.power_w[first:-1], active.power_w)


def _captures():
    stop = 0
    for index, dt in enumerate((0.01, 0.02, 0.01)):
        row = capture(index, duration=dt, member_motion=motion_record(0.0))
        stop += dt
        row.time_s = stop
        row.shape_labels = dict(enumerate(row.shape_labels))
        yield row


@pytest.mark.parametrize("core, bounds", [
    (0.01, [(0, 1), (1, 3), (3, 4)]),
    (0.03, [(0, 3), (3, 4)]),
    (0.04, [(0, 4)]),
])
def test_grouped_reader_follows_unequal_intervals(core, bounds):
    reader = WindowReader(ContactBatchReader(_captures), core_s=core)
    observed = ObservationReader()
    observed.duration_s = 0.04
    transformer = StreamingApplyTransformer(
        observed, ContactReader(reader.iter_windows()), Sink(), Sink())
    windows = tuple(transformer.iter_windows())
    assert [(w.start_sample, w.stop_sample) for w in windows] == bounds
    assert [w.tail_stop_sample for w in windows] == [b for _, b in bounds]
    assert [w.pre_roll_start_sample for w in windows] == [
        a for a, _ in bounds]


def _late_controls():
    from dataclasses import replace
    from tests.sensors.audio.test_replay_intervals import _control

    first, second = _substep_captures(2)
    first.duration_s = first.time_s = 449 / 30
    second.duration_s = 1 / 30
    second.time_s = 15.0
    for row in (first, second):
        run, = row.pair_impact_runs
        peak = run.peak_substep_normal_impulse_ns / (row.duration_s / 6)
        row.pair_impact_runs = (replace(run, peak_normal_force_n=peak),)
        control = _control(row)
        control.contact_points["duration_s"].fill(row.duration_s / 6)
        yield control


def _late_source(rows):
    from tests.sensors.audio.test_online_pbr import Observer
    from sensetwin.sensors.audio.online_pbr import (
        ContactIntervals, IntervalCounts,
    )
    from types import SimpleNamespace

    observer = Observer()
    cfg = observer.contacts
    reader = SimpleNamespace(
        cfg=cfg, manifest={"policy": cfg.runtime_policy()})
    sink = IntervalCounts()
    clock = ContactIntervals(reader, sink, sink)

    def scene(dt, start, stop):
        return observer.observation(dt, 0, observer.objects(), (), ())

    for row in rows:
        window = clock.apply(row, scene)
    source, = window.observation.friction_sources
    return source


def test_late_friction_uses_observation_sample_origin(tmp_path):
    from sensetwin.sensors.audio.automatic_contact_io import (
        open_automatic_contacts,
    )

    rows = tuple(_late_controls())
    live = _late_source(rows)
    assert live.time_origin_s == 449 / 30
    contacts, _ = _save_capture(tmp_path, rows)
    _write_sidecar(tmp_path / "contact_substeps.npz", rows)
    replay = _late_source(open_automatic_contacts(contacts).iter_batches())
    assert replay.time_origin_s == live.time_origin_s
    expected = resample_friction_source(live, 1600)
    actual = resample_friction_source(replay, 1600)
    np.testing.assert_array_equal(actual.power_w, expected.power_w)
