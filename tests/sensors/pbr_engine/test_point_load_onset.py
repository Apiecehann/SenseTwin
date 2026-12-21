"""First compression after unloaded proximity on the measured path."""

import numpy as np
import pytest

from sensetwin.sensors.audio.automatic_contact_solve import seal
from sensetwin.sensors.audio.pbr_engine.render.native_batch import NativeBatch
from sensetwin.sensors.audio.pbr_engine.render.point_reconstruction import (
    _inputs,
)
from test_native_parity import native_lib
from test_point_recovery import _batch, _render, _saved
from test_point_stream import _compare
from test_point_trial import scene


def _capture(index, loads, speed=.535):
    batch = _batch(index, index * 8, 8, "valid", rows=len(loads))
    data = batch.contact_points
    data["force_on_body0_world_n"][:] = 0.
    data["force_on_body0_world_n"][:, 2] = -np.asarray(loads)
    data["relative_velocity_m_s"][:] = (0., 0., speed)
    data["post_relative_velocity_m_s"][:] = (0., 0., .493)
    seal(data)
    return batch


def _pulses(steps):
    items = tuple((step.normals, 0) for step in steps)
    return [key for key, path in _inputs(items) if path.duration_s]


def test_first_loaded_manifold_and_replay(native_lib, scene):
    native = NativeBatch(native_lib)
    rows = (_capture(0, [0.]), _capture(1, [0., 0.]),
            _capture(2, [2.662, 6.384, 0.]), _capture(3, [1.]))
    live = _render(native, scene, rows)
    assert _pulses(live) == [(2, 0), (2, 1)]
    points = live[2].normals.capture.steps[0].increments
    assert all(i.onset_s == 0. and i.unloaded_before for i in points)
    assert not any(step.verified.drives for step in live[:2])
    replay = []
    prior = None
    for row in _saved(rows):
        prior, = _render(native, scene, (row,), prior)
        replay.append(prior)
    assert _pulses(replay) == _pulses(live)
    for first, second in zip(live, replay, strict=True):
        _compare(first.verified, second.verified)


@pytest.mark.parametrize("speed", [.535, 0.])
def test_only_separation_rearms_compression(native_lib, scene, speed):
    native = NativeBatch(native_lib)
    rows = (_capture(0, [1.], speed), _capture(1, [0.]),
            _batch(2, 16, 8, "fault"), _capture(3, [0.]),
            _capture(4, [1.]), _batch(5, 40, 8, "quiet"),
            _capture(6, [0.]), _capture(7, [1.]))
    live = _render(native, scene, rows)
    assert _pulses(live[1:]) == [(7, 0)]
    resumed, = live[4].normals.capture.steps[0].increments
    assert resumed.onset_s == 0.


@pytest.mark.parametrize("ticks", [1, 6, 7])
def test_prediction_expiry_never_rearms(native_lib, scene, ticks):
    rows = [_capture(0, [1.])]
    for i in range(1, ticks + 1):
        rows.append(_batch(i, 8 * i, 8, "fault"))
    rows.append(_capture(ticks + 1, [1.]))
    live = _render(NativeBatch(native_lib), scene, rows)
    assert bool(live[-2].verified.drives) == (ticks <= 6)
    assert _pulses(live) == [(0, 0)]


def test_unknown_compression_cannot_be_replayed(native_lib, scene):
    rows = (_capture(0, [0.]), _batch(1, 8, 8, "fault"),
            _capture(2, [0.]), _capture(3, [1.]))
    live = _render(NativeBatch(native_lib), scene, rows)
    assert not _pulses(live)
