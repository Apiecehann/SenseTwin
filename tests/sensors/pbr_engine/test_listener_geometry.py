"""Absolute-time spans preserve retarded listener geometry."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.render import (
    listener as listener_module,
)
from sensetwin.sensors.audio.pbr_engine.render.listener import (
    ListenerContext, _sample_axis, listener_gain_track,
)
from sensetwin.sensors.audio.pbr_engine.render.listener_geometry import (
    retarded_geometry, retarded_span,
)


def _listener(count=4800, moving=False):
    times = np.arange(count) / 48000.0
    positions = np.column_stack((
        1.0 + (0.1 * times if moving else np.zeros(count)),
        np.full(count, 0.2), np.full(count, 0.4)))
    return ListenerContext(SimpleNamespace(id="mic"), positions,
                           np.tile((0., 0., 0., 1.), (count, 1)), moving)


def _old_receiver_at(positions, times):
    samples = np.asarray(times, dtype=float) * SR
    return np.stack([
        np.interp(samples, np.arange(len(positions)), positions[:, axis])
        for axis in range(3)
    ], axis=-1)


@pytest.mark.parametrize("moving", [False, True])
@pytest.mark.parametrize("times", [
    0.0,
    [-1.0 / SR, 0.0, 1.5 / SR, 20.0],
    [[-0.25, 0.5], [1.75, 3.0]],
])
def test_receiver_at_matches_old_formula(moving, times):
    listener = _listener(count=17, moving=moving)
    if moving:
        listener.positions[:, 1] = listener.positions[:, 0] ** 2
        listener.positions[:, 2] = np.sin(listener.positions[:, 0])
    actual = listener.receiver_at(times)
    expected = _old_receiver_at(listener.positions, times)
    assert actual.shape == np.shape(times) + (3,)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("moving", [False, True])
@pytest.mark.parametrize("times", [0.0, [], np.zeros((2, 3))])
def test_static_receiver_at_returns_read_only_broadcast(times, moving,
                                                       monkeypatch):
    base = _listener(count=17)
    listener = ListenerContext(base.spec, base.positions, base.quaternions,
                               moving)
    expected = _old_receiver_at(listener.positions, times)

    def reject_interpolation(*args, **kwargs):
        raise AssertionError("static receiver_at must not interpolate")

    monkeypatch.setattr(listener_module.np, "interp", reject_interpolation)
    actual = listener.receiver_at(times)
    assert actual.shape == np.shape(times) + (3,)
    if actual.size:
        assert np.shares_memory(actual, listener.positions)
    assert not actual.flags.writeable
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("moving", [False, True])
def test_receiver_at_caches_exact_static_position_check(moving, monkeypatch):
    original_all = np.all
    calls = []

    def record_all(*args, **kwargs):
        calls.append(args)
        return original_all(*args, **kwargs)

    monkeypatch.setattr(listener_module.np, "all", record_all)
    listener = _listener(count=17, moving=moving)
    listener.receiver_at([0.0, 1.0])
    listener.receiver_at(0.0)
    assert len(calls) == 1
    assert "_static_positions" not in repr(listener)


def test_moving_receiver_at_uses_read_only_local_axis(monkeypatch):
    listener = _listener(count=17, moving=True)
    axis = _sample_axis(len(listener.positions))
    original_interp = np.interp
    seen = []

    def record_interp(samples, xp, fp):
        seen.append(xp)
        return original_interp(samples, xp, fp)

    monkeypatch.setattr(listener_module.np, "interp", record_interp)
    listener.receiver_at(np.array([0.0, 0.5]))
    listener.receiver_at(0.25)
    assert len(seen) == 6
    assert all(np.array_equal(xp, axis) for xp in seen)
    assert not np.shares_memory(_sample_axis(len(listener.positions)), axis)
    assert not np.shares_memory(
        _sample_axis(len(listener.positions) + 1), axis)
    assert not axis.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        axis[0] = 99


@pytest.mark.parametrize("moving", [False, True])
def test_receiver_at_preserves_time_conversion_errors(moving):
    listener = _listener(count=17, moving=moving)
    with pytest.raises(ValueError):
        listener.receiver_at(["not a time"])


def test_receiver_at_preserves_empty_positions_error():
    listener = _listener(count=0)
    with pytest.raises(ValueError, match="sample points is empty"):
        listener.receiver_at(0.0)


def test_span_geometry_matches_full_clip_slice():
    count = 4800
    times = np.arange(count) / 48000.0
    source = np.column_stack((
        0.02 * np.sin(2.0 * np.pi * times),
        np.full(count, 0.1), np.full(count, 0.2)))
    listener = _listener(count, moving=True)
    full, full_time = retarded_geometry(source, listener, count)
    span = (960, 2880)
    local, local_time = retarded_geometry(source, listener, count, span)
    np.testing.assert_array_equal(local, full[span[0]:span[1]])
    np.testing.assert_array_equal(local_time, full_time[span[0]:span[1]])


def test_absolute_span_clamps_only_source_before_zero():
    count = 4800
    times = np.arange(count) / SR
    source = np.column_stack((0.02 * np.sin(2.0 * np.pi * times),
                              np.full(count, 0.1), np.full(count, 0.2)))
    listener = _listener(count, moving=True)
    seen = []

    def receiver_at(values):
        seen.append(np.array(values, copy=True))
        return listener.receiver_at(values)

    proxy = SimpleNamespace(
        positions=listener.positions, receiver_at=receiver_at)
    span = (1, 128)
    local, local_time = retarded_geometry(source, proxy, count, span)
    assert local_time[0] < 0.0
    expected = np.linalg.norm(source[0] - listener.positions[span[0]])
    assert local[0] == pytest.approx(expected, rel=1.0e-14)
    expected_times = (np.arange(span[1] - span[0]) + span[0]) / SR
    assert seen and all(np.array_equal(value, expected_times)
                        for value in seen)


def test_held_source_span_matches_absolute_full_track():
    count = 4800
    start, stop = 960, 2880
    listener = _listener(count, moving=True)
    local_source = np.column_stack((
        0.02 * np.sin(2.0 * np.pi * np.arange(stop - start) / SR),
        np.full(stop - start, 0.1), np.full(stop - start, 0.2)))
    full_source = np.broadcast_to(local_source[0], (count, 3)).copy()
    full_source[start:stop] = local_source
    full_source[stop:] = local_source[-1]
    full, full_time = retarded_geometry(full_source, listener, count)
    local, local_time = retarded_geometry(
        full_source, listener, count, (start, stop))
    held, held_time = retarded_span(
        local_source, listener, count, (start, stop))
    np.testing.assert_array_equal(local, full[start:stop])
    np.testing.assert_array_equal(local_time, full_time[start:stop])
    np.testing.assert_array_equal(held, local)
    np.testing.assert_array_equal(held_time, local_time)


class _RetardedGainSource:
    def gain_track(self, receivers, receiver_at, sample_rate):
        times = np.arange(len(receivers), dtype=float) / sample_rate
        retarded = receiver_at(times - 48.0 / sample_rate)
        return (retarded[:, 0] + 1j * retarded[:, 1])[None, :]


def test_local_moving_listener_gains_use_absolute_retarded_times():
    listener = _listener(moving=True)
    bank = SimpleNamespace(
        frequency_hz=np.array((100.0,)),
        radiation_source=_RetardedGainSource())
    start, stop = 960, 2880
    full = listener_gain_track(bank, len(listener.positions), context=listener)
    local_context = listener.window(start, stop)
    local = listener_gain_track(bank, stop - start, context=local_context)
    np.testing.assert_allclose(
        local, full[:, start:stop], rtol=0.0, atol=1e-14)
    assert local_context.start_sample == start
    assert not np.allclose(local, full[:, :stop - start])


def test_locally_static_window_delegates_retarded_history_to_parent():
    listener = _listener(moving=True)
    start, stop = 960, 2880
    positions = np.tile(listener.positions[start], (stop - start, 1))
    local = listener.replace_window(
        positions, listener.quaternions[start:stop], start, False)
    times = np.array((start - 96, start, stop - 1)) / SR
    assert local._static_positions
    np.testing.assert_array_equal(
        local.receiver_at(times), listener.receiver_at(times))
