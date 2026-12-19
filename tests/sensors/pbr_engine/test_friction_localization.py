"""Automatic friction sources use the local observation clock."""
import numpy as np
import pytest
from dataclasses import replace

from sensetwin.sensors.audio.automatic_contact_friction_sources import (
    localize_continuous_friction_sources,
)
from sensetwin.sensors.audio.pbr_engine.core.friction_tracks import (
    ContinuousFrictionSourceError, resample_friction_source_active,
)
from test_friction_render import (
    _observation, _prepare, _renderer, _source, native_lib,
)


def test_nonzero_offset_localizes_times_without_replacing_arrays():
    source = replace(_source(), start_s=13.0, end_s=13.04,
                     sample_times_s=(13.0, 13.02))
    localized = localize_continuous_friction_sources((source,), 13.0)
    assert len(localized) == 1
    actual = localized[0]
    assert actual.source_id == source.source_id
    assert actual.start_s == 0.0
    assert actual.end_s == pytest.approx(.04)
    assert actual.sample_times_s == pytest.approx((0.0, .02))
    assert actual.normal_load_n is source.normal_load_n
    assert actual.power_w is source.power_w
    assert source.start_s == 13.0
    assert source.sample_times_s == pytest.approx((13.0, 13.02))


def test_zero_offset_preserves_local_source_times():
    source = replace(_source(), start_s=.5, end_s=.75,
                     sample_times_s=(.5, .75))
    actual = localize_continuous_friction_sources((source,), 0.0)[0]
    assert actual.start_s == .5 and actual.end_s == .75
    assert actual.sample_times_s == pytest.approx((.5, .75))


@pytest.mark.parametrize("start", [np.nextafter(447 / 30, 0), 14.89])
def test_crossing_source_holds_measurement_at_first_sample(start):
    offset = 447 / 30
    absolute = replace(_source(), start_s=start, end_s=448 / 30,
                       sample_times_s=(start, offset + .02))
    local, = localize_continuous_friction_sources((absolute,), offset)
    assert local.start_s == 0
    assert local.end_s == absolute.end_s - offset
    assert local.sample_times_s[0] == start - offset
    sampled, first = resample_friction_source_active(local, 1600)
    assert first == 0
    assert sampled.power_w[0] == absolute.power_w[0]


@pytest.mark.parametrize("offset", [.04, .05])
def test_already_ended_source_has_no_local_interval(offset):
    assert localize_continuous_friction_sources((_source(),), offset) == ()


@pytest.mark.parametrize("start", [-.01, .04, .05])
def test_invalid_absolute_span_is_rejected(start):
    with pytest.raises(ContinuousFrictionSourceError, match="Friction span"):
        replace(_source(), start_s=start, end_s=.04)


def test_invalid_window_is_rejected():
    with pytest.raises(ValueError, match="offset"):
        localize_continuous_friction_sources((_source(),), np.inf)


def test_localized_source_dispatches_native_bilateral_jobs(native_lib):
    import numpy as np

    absolute = replace(_source(), start_s=13.0, end_s=13.04,
                       sample_times_s=(13.0, 13.02))
    source = localize_continuous_friction_sources((absolute,), 13.0)[0]
    renderer = _renderer(native_lib)
    native = renderer.native_batch
    calls = []

    class CountingBatch:
        def run(self, jobs, *, owners=()):
            calls.append(len(jobs))
            return native.run(jobs, owners=owners)

    renderer.native_batch = CountingBatch()
    prepared = _prepare(renderer, _observation((source,)))
    assert len(prepared.sources) == 1
    assert prepared.sources[0].start == 0
    audio, _metadata = prepared.render_raw(renderer, False)
    assert calls and sum(calls) > 0
    assert np.any(audio)
