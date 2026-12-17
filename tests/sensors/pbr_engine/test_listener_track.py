"""Listener validation, interpolation and direct source propagation."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from retarded_reference import bisection_distance, clamped_position
from sensetwin.sensors.audio.pbr_engine.core.acoustic_frame import AcousticFrame
from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR, SR
from sensetwin.sensors.audio.pbr_engine.core.microphone import (
    MicrophoneFrame, MicrophonePose, MicrophoneSpec,
)
from sensetwin.sensors.audio.pbr_engine.render.listener import (
    _registered_sources, active_listener, build_listener_track,
    listener_distance_scale, listener_gain, listener_gain_track,
    propagate_compact,
)
from sensetwin.sensors.audio.pbr_engine.render.pressure_budget import (
    FULL_FIELD_CREDIT_SCALE, PressureBudgetMixin,
)


def _pose(x=0.0, quaternion=(0.0, 0.0, 0.0, 1.0)):
    return MicrophonePose((x, 0.0, 0.0), quaternion)


def _track(poses, duration=0.001, frame=None):
    n = round(duration * SR)
    spec = MicrophoneSpec("mic")
    frames = tuple(MicrophoneFrame(index * duration / (len(poses) - 1),
                                   (pose,))
                   for index, pose in enumerate(poses))
    return build_listener_track(
        (spec,), frames, n, duration, acoustic_frame=frame).contexts[0]


def test_track_interpolates_position_and_shortest_path_slerp():
    half = np.sqrt(0.5)
    context = _track([_pose(0.0), _pose(0.2, (0.0, 0.0, half, half))])
    assert context.moving
    times = np.array([[0.0, 0.0005], [0.0005, 0.001]])
    assert context.receiver_at(times).shape == (2, 2, 3)
    np.testing.assert_allclose(context.positions[:, 0],
                               np.arange(48) / 48 * 0.2)
    np.testing.assert_allclose(context.quaternions[24],
                               (0.0, 0.0, np.sin(np.pi / 8), np.cos(np.pi / 8)),
                               atol=1e-12)


def test_static_track_keeps_scalar_listener_semantics():
    context = _track([_pose(3.0), _pose(3.0)])
    assert not context.moving
    np.testing.assert_array_equal(context.positions[:, 0], 3.0)


def test_frame_transforms_microphone_position_and_orientation():
    half = 2 ** -0.5
    frame = AcousticFrame((1, 1, 1), ((0, -1, 0), (1, 0, 0), (0, 0, 1)))
    pose = MicrophonePose((1, 2, 3), (0, 0, half, half))
    context = _track([pose, pose], frame=frame)
    assert not context.moving
    np.testing.assert_allclose(context.positions[0], (-1, 0, 2), atol=1e-14)
    expected = (0, 0, 1, 0)
    np.testing.assert_allclose(context.quaternions[0], expected, atol=1e-14)


def test_identity_frame_preserves_listener_arithmetic_bitwise():
    poses = [_pose(1.0, (0, 0, 2 ** -0.5, 2 ** -0.5)), _pose(1.001)]
    plain = _track(poses)
    identity = _track(poses, frame=AcousticFrame())
    np.testing.assert_array_equal(plain.positions.view(np.uint64),
                                  identity.positions.view(np.uint64))
    np.testing.assert_array_equal(plain.quaternions.view(np.uint64),
                                  identity.quaternions.view(np.uint64))


def test_duplicate_specs_and_unaligned_frames_are_rejected():
    spec = MicrophoneSpec("mic")
    frames = (MicrophoneFrame(0.0, (_pose(),)),
              MicrophoneFrame(0.001, (_pose(),)))
    with pytest.raises(ValueError, match="unique"):
        build_listener_track((spec, spec), frames, 48, 0.001)
    two = (spec, MicrophoneSpec("other"))
    with pytest.raises(ValueError, match="align"):
        build_listener_track(two, frames, 48, 0.001)


@pytest.mark.parametrize("times", ((0.001, 0.0), (0.0, 0.0),
                                  (0.001, 0.002)))
def test_frame_times_must_be_sorted_unique_and_cover_clip(times):
    frames = tuple(MicrophoneFrame(time, (_pose(),)) for time in times)
    with pytest.raises(ValueError, match="sorted|cover"):
        build_listener_track((MicrophoneSpec("mic"),), frames, 48, 0.001)


def test_listener_accepts_frames_bracketing_the_clip():
    frames = (MicrophoneFrame(0.0, (_pose(),)),
              MicrophoneFrame(0.002, (_pose(),)))
    track = build_listener_track((MicrophoneSpec("mic"),), frames, 48, 0.001)
    assert track.contexts[0].positions.shape == (48, 3)


def test_non_finite_and_non_unit_poses_are_rejected():
    bad_position = _pose()
    object.__setattr__(bad_position, "position", (0.0, np.nan, 0.0))
    bad_quaternion = _pose()
    object.__setattr__(bad_quaternion, "quaternion_xyzw", (0.0, 0.0, 0.0, 2.0))
    for pose in (bad_position, bad_quaternion):
        frames = (MicrophoneFrame(0.0, (pose,)),
                  MicrophoneFrame(0.001, (pose,)))
        with pytest.raises(ValueError, match="finite|unit"):
            build_listener_track((MicrophoneSpec("mic"),), frames, 48, 0.001)


def test_supersonic_interpolated_motion_is_rejected():
    with pytest.raises(ValueError, match="subsonic"):
        _track([_pose(0.0), _pose(C_AIR * 0.002)])


class _Source:
    def __init__(self):
        self.calls = []

    def gain(self, receiver):
        self.calls.append(("static", tuple(receiver)))
        return np.array([2.0 + 0.5j])

    def gain_track(self, receivers, receiver_at, sample_rate):
        self.calls.append(("moving", len(receivers), sample_rate))
        n = len(receivers)
        np.testing.assert_allclose(receiver_at(np.array([0.0, 0.001])),
                                   [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        return np.array([np.linspace(1.0, 3.0, n) + 0.25j])


def _bank():
    source = _Source()
    return SimpleNamespace(frequency_hz=np.array([100.0]),
                           radiation_source=source), source


def test_static_and_moving_gain_use_the_bank_source_directly():
    bank, source = _bank()
    token = active_listener.set(_track([_pose(), _pose()]))
    try:
        np.testing.assert_array_equal(listener_gain(bank), [2.0 + 0.5j])
        track = listener_gain_track(bank, 48)
        assert track.shape == (1, 48)
        np.testing.assert_allclose(track[0].real, np.linspace(1.0, 3.0, 48))
    finally:
        active_listener.reset(token)
    assert source.calls == [("static", (0.0, 0.0, 0.0)),
                            ("moving", 48, SR)]


def test_compact_source_uses_distance_and_acoustic_delay_directly():
    context = _track([_pose(3.43), _pose(3.43)], duration=0.1)
    source = np.zeros(round(0.1 * SR))
    source[100] = 2.0
    token = active_listener.set(context)
    sources_token = _registered_sources.set(())
    try:
        pressure = propagate_compact(source, (0.0, 0.0, 0.0), len(source))
        expected_at = 100 + round(3.43 / C_AIR * SR)
        assert pressure[expected_at] == pytest.approx(2.0 / 3.43)
        assert np.max(np.abs(pressure[:expected_at])) == 0.0
        scale = listener_distance_scale(len(source))
        assert np.all(np.isfinite(scale))
        assert np.max(scale) == pytest.approx(1.0 / 3.43**2)
    finally:
        _registered_sources.reset(sources_token)
        active_listener.reset(token)


def test_moving_source_uses_retarded_emission_geometry():
    n = round(0.1 * SR)
    context = _track([_pose(1.0), _pose(1.0)], duration=0.1)
    source_position = np.zeros((n, 3))
    source_position[:, 0] = np.linspace(0.0, 10.0, n)
    strength = np.zeros(n)
    strength[100] = 1.0
    token = active_listener.set(context)
    sources_token = _registered_sources.set(())
    try:
        pressure = propagate_compact(strength, source_position, n)
        origin = source_position[100, 0]
        distance = abs(1.0 - origin)
        delayed = 100.0 + distance*SR/C_AIR
        arrival = round(delayed)
        assert np.argmax(np.abs(pressure)) == arrival
        distance = bisection_distance(
            lambda value: clamped_position(source_position, value, SR),
            lambda _value: np.array([1.0, 0.0, 0.0]),
            arrival / SR, 101.0)
        retarded = arrival - distance * SR / C_AIR
        expected = np.interp(
            retarded, np.arange(n), strength, left=0.0, right=0.0) / distance
        assert pressure[arrival] == pytest.approx(expected)
        scale = listener_distance_scale(n)
        current_distance = abs(1.0 - source_position[2400, 0])
        assert scale[2400] > 1.0 / current_distance**2
        assert np.all(np.isfinite(scale))
    finally:
        _registered_sources.reset(sources_token)
        active_listener.reset(token)


def test_modal_only_budget_keeps_conservative_unit_geometry():
    context = _track([_pose(10.0), _pose(10.0)], duration=0.1)
    token = active_listener.set(context)
    sources_token = _registered_sources.set(())
    try:
        np.testing.assert_array_equal(
            listener_distance_scale(round(0.1 * SR)), 1.0)
    finally:
        _registered_sources.reset(sources_token)
        active_listener.reset(token)


def test_event_credit_arrives_with_the_delayed_receiver_geometry():
    context = _track([_pose(3.43), _pose(3.43)], duration=0.1)
    event = SimpleNamespace(time_s=0.001, energy_j=1.0,
                            position_m=(0.0, 0.0, 0.0))
    obs = SimpleNamespace(n_samples=round(0.1 * SR), events=[event],
                          power_w_48k=np.zeros(round(0.1 * SR)))
    token = active_listener.set(context)
    sources_token = _registered_sources.set(())
    try:
        credit = PressureBudgetMixin._contact_credit(obs)
        arrival = round(0.001 * SR) + round(3.43 / C_AIR * SR)
        assert credit[round(0.001 * SR)] == 0.0
        assert credit[arrival] == pytest.approx(
            FULL_FIELD_CREDIT_SCALE / 3.43**2)
    finally:
        _registered_sources.reset(sources_token)
        active_listener.reset(token)


@pytest.mark.parametrize("arrival,credited", [(47, True), (48, False)])
def test_event_credit_requires_arrival_inside_clip(arrival, credited):
    distance = arrival*C_AIR/SR
    context = _track([_pose(distance), _pose(distance)])
    event = SimpleNamespace(time_s=0.0, energy_j=1.0,
                            position_m=(0.0, 0.0, 0.0))
    obs = SimpleNamespace(n_samples=48, events=[event],
                          power_w_48k=np.zeros(48))
    token = active_listener.set(context)
    sources_token = _registered_sources.set(())
    try:
        credit = PressureBudgetMixin._contact_credit(obs)
    finally:
        _registered_sources.reset(sources_token)
        active_listener.reset(token)
    if credited:
        assert credit[arrival] == pytest.approx(
            FULL_FIELD_CREDIT_SCALE/distance**2)
        assert np.count_nonzero(credit) == 1
    else:
        np.testing.assert_array_equal(credit, np.zeros(48))


def test_late_event_credit_does_not_silence_pressure_before_clip():
    context = _track([_pose(2.0), _pose(2.0)])
    event = SimpleNamespace(time_s=0.0, energy_j=1.0,
                            position_m=(0.0, 0.0, 0.0))
    obs = SimpleNamespace(n_samples=48, events=[event],
                          power_w_48k=np.zeros(48))
    token = active_listener.set(context)
    sources_token = _registered_sources.set(())
    try:
        pcm, meta = PressureBudgetMixin()._finalize_listener_pcm(
            np.full(48, 1.0e3), obs)
    finally:
        _registered_sources.reset(sources_token)
        active_listener.reset(token)
    np.testing.assert_array_equal(pcm, np.ones(48, dtype=np.float32))
    assert meta["pressure_budget"]["listener_credit_work_j"] == 0.0
    assert meta["pressure_budget"]["clipped"]


def test_listener_extreme_pressure_reports_float32_conversion_overflow():
    context = _track([_pose(10.0), _pose(10.0)], duration=0.1)
    obs = SimpleNamespace(n_samples=round(0.1 * SR), events=[],
                          power_w_48k=np.zeros(round(0.1 * SR)))
    token = active_listener.set(context)
    sources_token = _registered_sources.set(())
    try:
        with np.errstate(over="ignore"), pytest.raises(
                ValueError, match="finite"):
            PressureBudgetMixin()._finalize_listener_pcm(
                np.full(obs.n_samples, 1.0e100), obs)
    finally:
        _registered_sources.reset(sources_token)
        active_listener.reset(token)
