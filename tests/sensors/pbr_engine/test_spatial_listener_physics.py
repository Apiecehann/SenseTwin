"""Independent analytic checks for direct spatial-listener physics."""
from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from retarded_reference import (
    bisection_distance, linear_sample, point_gain, rising_crossings,
)
from sensetwin.sensors.audio.pbr_engine.core.constants import (
    C_AIR, RHO_AIR, SR,
)
from sensetwin.sensors.audio.pbr_engine.core.microphone import (
    MicrophoneFrame, MicrophonePose, MicrophoneSpec,
)
from sensetwin.sensors.audio.pbr_engine.physics import radiation_track
from sensetwin.sensors.audio.pbr_engine.physics.listener import (
    AssemblyRadiationSource,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation import (
    SurfaceAperture,
)
from sensetwin.sensors.audio.pbr_engine.render.listener import (
    _registered_sources, active_listener, build_listener_track,
    listener_gain, listener_gain_track, propagate_compact,
)


def _pose(x=0.0):
    return MicrophonePose((x, 0.0, 0.0))


def _context(positions, name="mic"):
    positions = np.asarray(positions, dtype=float)
    count = len(positions)
    ends = (MicrophonePose(tuple(positions[0])),
            MicrophonePose(tuple(positions[-1])))
    frames = tuple(MicrophoneFrame(index * count / SR, (pose,))
                   for index, pose in enumerate(ends))
    spec = MicrophoneSpec(name)
    track = build_listener_track((spec,), frames, count, count / SR)
    return track.contexts[0]


def _moving_context(initial, speed, count, name="mic"):
    duration = count / SR
    frames = (MicrophoneFrame(0.0, (_pose(initial),)),
              MicrophoneFrame(duration, (_pose(initial + speed * duration),)))
    track = build_listener_track((MicrophoneSpec(name),), frames,
                                 count, duration)
    return track.contexts[0]


@contextmanager
def _listening(context):
    token = active_listener.set(context)
    sources = _registered_sources.set(())
    try:
        yield
    finally:
        _registered_sources.reset(sources)
        active_listener.reset(token)


def _node_source(points, weights=None, frequencies=(700.0,)):
    points = np.asarray(points, dtype=float)
    weights = np.ones(len(points)) if weights is None else weights
    apertures = tuple(SurfaceAperture(
        point[None, :], np.asarray([weight]),
        [(hz, 1.0) for hz in frequencies],
        lambda index, values: np.ones(len(values)),
    ) for point, weight in zip(points, weights))
    count = len(frequencies)
    return AssemblyRadiationSource(
        apertures, {}, tuple(np.eye(count) for _ in points),
        np.asarray(frequencies), tuple(np.zeros(count) for _ in points),
        (None,) * len(points), count,
    )


def _bank(source):
    return SimpleNamespace(frequency_hz=np.asarray(source.frequencies),
                           radiation_source=source)


def _point_gain(point, frequency, receiver_at, time):
    point = np.asarray(point, dtype=float)
    current = np.linalg.norm(point - receiver_at(time))
    retarded = receiver_at(time - current / C_AIR)
    distance = np.linalg.norm(point - retarded)
    phase = -2j * np.pi * frequency * distance / C_AIR
    return 0.5 * RHO_AIR * frequency * np.exp(phase) / distance


def _moving_point_gain(point, frequency, receiver_at, time, speed):
    distance = bisection_distance(
        lambda _time: np.asarray(point), receiver_at, time, speed)
    return point_gain(point, frequency, distance)


def test_static_and_tracked_gains_match_independent_rayleigh_formula():
    point, receiver = (0.1, 0.05, 0.0), (0.2, -0.1, 1.4)
    frequencies = (250.0, 900.0)
    source = _node_source([point], frequencies=frequencies)
    context = _context(np.tile(receiver, (8, 1)))
    expected = np.asarray([
        _point_gain(point, hz, lambda time: np.asarray(receiver), 0.0)
        for hz in frequencies
    ])
    with _listening(context):
        static = listener_gain(_bank(source))
        tracked = listener_gain_track(_bank(source), len(context.positions))
    np.testing.assert_allclose(static, expected, rtol=2.0e-14)
    repeated = np.repeat(expected[:, None], 8, axis=1)
    np.testing.assert_allclose(tracked, repeated, rtol=2.0e-14)


@pytest.mark.parametrize("second_weight", [1.0, -1.0],
                         ids=["coherent", "opposite-phase"])
def test_two_resolved_sources_sum_complex_pressure(second_weight):
    first, second = (-0.02, 0.0, 0.0), (0.02, 0.0, 0.0)
    receiver = np.asarray((0.0, 0.0, 1.5))
    source = _node_source([first, second], [1.0, second_weight])
    expected = sum(weight * _point_gain(
        point, 700.0, lambda time: receiver, 0.0)
        for point, weight in ((first, 1.0), (second, second_weight)))
    with _listening(_context(np.tile(receiver, (4, 1)))):
        actual = listener_gain(_bank(source))[0]
    np.testing.assert_allclose(actual, expected, rtol=2.0e-14, atol=1.0e-15)
    if second_weight < 0.0:
        assert abs(actual) < 1.0e-14
    else:
        assert actual.imag != 0.0


def test_moving_gain_track_never_uses_a_one_metre_waveform(monkeypatch):
    point, speed, count = (0.0, 0.0, 0.0), 20.0, 192
    source = _node_source([point], frequencies=(300.0, 900.0))
    context = _moving_context(1.0, speed, count)
    sample_times = np.arange(count) / SR

    def moving(time):
        time = np.asarray(time)
        x = np.interp(time, sample_times, 1.0 + speed * sample_times)
        return np.stack((x, np.zeros_like(time), np.zeros_like(time)), axis=-1)

    def forbidden(*args, **kwargs):
        raise AssertionError("track used a static one-metre projection")

    monkeypatch.setattr(source.apertures[0], "gain_at", forbidden)
    monkeypatch.setattr(radiation_track, "project_aperture", forbidden)
    with _listening(context):
        actual = listener_gain_track(_bank(source), count)
    expected = np.asarray([[
        _moving_point_gain(point, hz, moving, time, 0.0)
        for time in sample_times
    ] for hz in source.frequencies])
    np.testing.assert_allclose(actual, expected, rtol=1.0e-12)
    np.testing.assert_allclose(
        actual[:, 0], [point_gain(point, hz, 1.0)
                       for hz in source.frequencies], rtol=1.0e-14)
    assert np.max(np.abs(actual[:, -1] - actual[:, 0])) > 0.01


def test_compact_source_has_exact_fractional_delay_and_inverse_amplitude():
    count, distance = 256, 2.37
    strength = np.arange(count, dtype=float)
    context = _context(np.full((count, 3), (distance, 0.0, 0.0)))
    retarded = np.arange(count) - distance * SR / C_AIR
    expected = linear_sample(strength, retarded) / distance
    with _listening(context):
        actual = propagate_compact(strength, (0.0, 0.0, 0.0), count)
    np.testing.assert_allclose(actual, expected, rtol=2.0e-15, atol=1.0e-15)


def test_moving_receiver_doppler_matches_instantaneous_frequency_formula():
    count, frequency, speed = 960, 1000.0, 20.0
    times = np.arange(count) / SR
    source = np.cos(2.0 * np.pi * frequency * times)
    context = _moving_context(4.0, speed, count)
    with _listening(context):
        pressure = propagate_compact(source, (0.0, 0.0, 0.0), count)
    crossings = rising_crossings(pressure)
    observed = SR / np.median(np.diff(crossings))
    expected = frequency * (1.0 - speed / C_AIR)
    assert observed == pytest.approx(expected, rel=3.0e-4)
    assert observed < frequency
    assert pressure[0] == 0.0
    index = 900
    distance = 4.0 + speed * times[index]
    retarded = times[index] - distance / C_AIR
    assert pressure[index] == pytest.approx(
        linear_sample(source, retarded * SR) / distance, rel=1.0e-13)


def test_moving_source_and_receiver_paths_are_not_reciprocal():
    count, speed = 960, 10.0
    times = np.arange(count) / SR
    strength = np.linspace(-0.2, 0.7, count)
    moving = np.column_stack((3.0 + speed * times, np.zeros(count),
                              np.zeros(count)))
    fixed = np.array([1.0, 0.0, 0.0])
    with _listening(_context(np.tile((1.0, 0.0, 0.0), (count, 1)))):
        forward = propagate_compact(strength, moving, count)
    with _listening(_moving_context(3.0, speed, count)):
        reverse = propagate_compact(strength, fixed, count)

    def source_at(values):
        values = np.asarray(values)
        return np.stack((np.interp(values, times, moving[:, 0]),
                         np.zeros_like(values), np.zeros_like(values)),
                        axis=-1)

    def receiver_at(values):
        values = np.asarray(values)
        return np.broadcast_to(fixed, values.shape + (3,))

    forward_distance = np.array([
        bisection_distance(source_at, receiver_at, time, speed)
        for time in times
    ])
    reverse_distance = np.array([
        bisection_distance(lambda _time: np.array([1.0, 0.0, 0.0]),
                           source_at, time, 0.0)
        for time in times
    ])
    sample_indices = np.arange(count)
    forward_expected = linear_sample(
        strength, sample_indices - forward_distance * SR / C_AIR)
    forward_expected /= forward_distance
    reverse_expected = linear_sample(
        strength, sample_indices - reverse_distance * SR / C_AIR)
    reverse_expected /= reverse_distance
    np.testing.assert_allclose(forward, forward_expected, rtol=1.0e-12,
                               atol=1.0e-14)
    np.testing.assert_allclose(reverse, reverse_expected, rtol=1.0e-12,
                               atol=1.0e-14)
    assert not np.array_equal(forward, reverse)


def test_fallback_requires_anchor_only_when_it_radiates():
    context = _context(np.tile((3.0, 0.0, 0.0), (3, 1)))

    def fallback(anchor, amplitude):
        return AssemblyRadiationSource(
            (None,), {}, (np.ones((1, 1)),), np.asarray([700.0]),
            (np.asarray([amplitude]),), (anchor,), 1,
        )

    with _listening(context):
        with pytest.raises(ValueError, match="anchor"):
            listener_gain(_bank(fallback(None, 2.0)))
        silent = listener_gain(_bank(fallback(None, 0.0)))
        bank = _bank(fallback((1.0, 0.0, 0.0), 2.0))
        anchored = listener_gain_track(bank, 3)
    np.testing.assert_array_equal(silent, [0.0])
    np.testing.assert_allclose(anchored, np.full((1, 3), 1.0))


def test_binding_specs_do_not_reapply_frames_and_keep_declared_order():
    specs = (MicrophoneSpec("far", _pose(99.0), "body"),
             MicrophoneSpec("near", _pose(-99.0), "body"))
    half = np.sqrt(0.5)
    rotated = (0.0, 0.0, half, half)
    end = (MicrophonePose((2.02, 0.0, 0.0), rotated),
           MicrophonePose((1.02, 0.0, 0.0), rotated))
    frames = (MicrophoneFrame(0.0, (_pose(2.0), _pose(1.0))),
              MicrophoneFrame(0.001, end))
    track = build_listener_track(specs, frames, 48, 0.001)
    assert tuple(item.spec.id for item in track.contexts) == ("far", "near")
    parents = tuple(item.spec.parent_id for item in track.contexts)
    assert parents == ("body", "body")
    times = np.arange(48) / SR
    np.testing.assert_allclose(track.contexts[0].positions[:, 0],
                               2.0 + 20.0 * times)
    np.testing.assert_allclose(track.contexts[1].positions[:, 0],
                               1.0 + 20.0 * times)
    expected_q = (0.0, 0.0, np.sin(np.pi / 8), np.cos(np.pi / 8))
    for context in track.contexts:
        np.testing.assert_allclose(context.quaternions[24], expected_q,
                                   atol=1.0e-14)


def test_invalid_sample_counts_and_source_tracks_are_rejected():
    frames = (MicrophoneFrame(0.0, (_pose(1.0),)),
              MicrophoneFrame(0.001, (_pose(1.0),)))
    with pytest.raises(ValueError, match="align"):
        build_listener_track((MicrophoneSpec("mic"),), frames, 47, 0.001)
    context = _context(np.tile((1.0, 0.0, 0.0), (8, 1)))
    with _listening(context):
        with pytest.raises(ValueError, match="sample count"):
            propagate_compact(np.ones(8), (0.0, 0.0, 0.0), 7)
        with pytest.raises(ValueError):
            propagate_compact(np.ones(8), np.zeros((2, 3)), 8)
