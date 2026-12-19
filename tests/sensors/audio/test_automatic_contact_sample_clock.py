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
