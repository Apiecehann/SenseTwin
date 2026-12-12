"""Allocation and bounded-window parity for prepared rigid bank output."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from fixtures import make_renderer, observation
from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.core.microphone import (
    MicrophoneFrame, MicrophonePose, MicrophoneSpec,
)
from sensetwin.sensors.audio.pbr_engine.render.listener import (
    active_listener, build_listener_track,
)
from sensetwin.sensors.audio.pbr_engine.render.prepared import (
    prepare_source_plan,
)
from sensetwin.sensors.audio.pbr_engine.render.rigid.prepared import (
    _render_banks, _render_impacts,
)
from sensetwin.sensors.audio.pbr_engine.render.windows import impact_span


def _observed(duration_s=0.5, time_s=0.005, moving=False):
    obs = observation("wood")
    obs = replace(obs, duration_s=duration_s,
                  n_samples=int(duration_s * SR))
    event = replace(obs.events[0], time_s=time_s, position_m=(0.0, 0.0, 0.0))
    specs = obs.microphones or (MicrophoneSpec("mic", MicrophonePose(
        (1.0, 0.0, 0.0))),)
    end = 1.001 if moving else 1.0
    frames = (MicrophoneFrame(0.0, tuple(spec.pose for spec in specs)),
              MicrophoneFrame(duration_s, tuple(
                  MicrophonePose((end, 0.0, 0.0)) for _ in specs)))
    return replace(obs, events=[event], microphones=specs,
                   microphone_frames=frames)


def _impact(renderer, obs):
    plan = prepare_source_plan(renderer, obs)
    assert plan is not None and plan.prepared is not None
    impact = plan.prepared.primary or plan.prepared.landing
    assert impact is not None
    return impact


class _BankSpy:
    def __init__(self, native):
        self.native = native
        self.calls = []

    def __getattr__(self, name):
        return getattr(self.native, name)

    def sdt_pbr_render_principled_bank_from_pulses(self, *args):
        self.calls.append(args)
        return getattr(
            self.native, "sdt_pbr_render_principled_bank_from_pulses")(*args)


def _install_spy(monkeypatch, renderer):
    spy = _BankSpy(renderer.sdt_so)
    monkeypatch.setattr(renderer, "sdt_so", spy)

    def forbidden(*args):
        raise AssertionError("full-clip per-bank renderer was called")

    monkeypatch.setattr(
        renderer, "_render_principled_bank_from_pulses", forbidden)
    return spy


def _assert_local_call(args, impact, clip_count):
    count = args[-1]
    modes = args[1]
    assert 0 < count < clip_count // 4
    assert args[8] == 1
    assert args[9].shape == (count,)
    assert args[11].shape == (count,)
    assert args[13] == impact.pulses.shape[1]
    stride = args[5]
    assert stride in (0, count)
    size = modes * (count if stride else 1)
    for pointer in args[3:5]:
        values = np.ctypeslib.as_array(pointer, shape=(size,))
        assert values.size == size


def _assert_gain_counts(counts, moving, clip_count):
    if moving:
        assert len(counts) == 2
        assert all(count < clip_count // 4 for count in counts)
    else:
        assert counts == []


@pytest.mark.parametrize("moving", [False, True])
def test_short_impact_uses_native_local_counts_and_shared_output(
        monkeypatch, moving):
    renderer = make_renderer()
    obs = _observed(moving=moving)
    impact = _impact(renderer, obs)
    spy = _install_spy(monkeypatch, renderer)
    from sensetwin.sensors.audio.pbr_engine.render.rigid import readout

    gain_counts = []
    original_gains = readout.listener_gain_track

    def counted_gains(bank, count, **kwargs):
        gain_counts.append(count)
        return original_gains(bank, count, **kwargs)

    monkeypatch.setattr(readout, "listener_gain_track", counted_gains)
    token = active_listener.set(build_listener_track(
        obs.microphones, obs.microphone_frames, obs.n_samples,
        obs.duration_s).contexts[0] if moving else None)
    try:
        audio = _render_banks(renderer, impact)
    finally:
        active_listener.reset(token)
    assert len(spy.calls) == 2
    for args in spy.calls:
        _assert_local_call(args, impact, obs.n_samples)
        assert args[11].base is audio
    _assert_gain_counts(gain_counts, moving, obs.n_samples)


def _full_reference(renderer, impact):
    audio = np.zeros(len(impact.seating))
    for bank in (impact.plan.body_a, impact.plan.body_b):
        audio += renderer._render_principled_bank_from_pulses(
            bank, impact.rows, impact.pulses, len(audio), impact.seating)
    return audio


@pytest.mark.parametrize("moving", [False, True])
@pytest.mark.parametrize("time_s", [0.0, 0.005, 0.1199])
def test_local_banks_match_full_reference_within_decay_bound(
        monkeypatch, moving, time_s):
    renderer = make_renderer()
    obs = _observed(duration_s=0.12, time_s=time_s, moving=moving)
    impact = _impact(renderer, obs)
    token = active_listener.set(build_listener_track(
        obs.microphones, obs.microphone_frames, obs.n_samples,
        obs.duration_s).contexts[0] if moving else None)
    try:
        expected = _full_reference(renderer, impact)
        actual = _render_banks(renderer, impact)
    finally:
        active_listener.reset(token)
    stop = max(impact_span(
        impact.rows, bank, obs.n_samples, impact.pulses.shape[1],
        impact.seating)[1] for bank in (impact.plan.body_a, impact.plan.body_b))
    np.testing.assert_allclose(actual, expected, rtol=1.0e-12, atol=1.0e-5)
    np.testing.assert_allclose(actual[stop:], 0.0, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("time_s", [0.0, 0.1199])
def test_clip_edge_local_banks_match_full_reference(time_s):
    renderer = make_renderer()
    impact = _impact(renderer, _observed(
        duration_s=0.12, time_s=time_s))
    expected = _full_reference(renderer, impact)
    actual = _render_banks(renderer, impact)
    np.testing.assert_allclose(actual, expected, rtol=1.0e-12, atol=1.0e-5)


def test_multi_event_local_origins_preserve_sample_roundtrip():
    renderer = make_renderer()
    obs = _observed()
    first = obs.events[0]
    obs = replace(obs, events=[first, replace(first, time_s=0.02)])
    impact = _impact(renderer, obs)
    expected = _full_reference(renderer, impact)
    actual = _render_banks(renderer, impact)
    np.testing.assert_allclose(actual, expected, rtol=1.0e-12, atol=1.0e-5)


def test_fixed_listener_readout_uses_cached_source_pose_flags(monkeypatch):
    from sensetwin.sensors.audio.pbr_engine.render.rigid import readout

    renderer = make_renderer()
    obs = _observed()
    listener = build_listener_track(
        obs.microphones, obs.microphone_frames, obs.n_samples,
        obs.duration_s).contexts[0]
    source = SimpleNamespace(poses=(np.zeros((16, 7)),),
                             constant_poses=(True,))
    calls = []
    original = readout.constant_source

    def counted(value):
        calls.append(value)
        return original(value)

    monkeypatch.setattr(readout, "constant_source", counted)
    token = active_listener.set(listener)
    try:
        assert readout._fixed_readout(
            SimpleNamespace(radiation_source=source), listener)
    finally:
        active_listener.reset(token)
    assert calls == [source]


def test_nonunit_seating_keeps_full_span_additive_fallback():
    renderer = make_renderer()
    impact = _impact(renderer, _observed())
    impact = replace(impact, seating=np.linspace(
        0.9, 1.0, len(impact.seating)))
    expected = _full_reference(renderer, impact)
    actual = _render_banks(renderer, impact)
    np.testing.assert_allclose(actual, expected, rtol=1.0e-12, atol=1.0e-5)


def test_punch_mass_selects_only_held_bank():
    renderer = make_renderer()
    impact = _impact(renderer, _observed())
    impact = replace(impact, plan=replace(impact.plan, punch_mass_kg=1.0))
    expected = renderer._render_principled_bank_from_pulses(
        impact.plan.body_a, impact.rows, impact.pulses,
        len(impact.seating), impact.seating)
    actual = _render_banks(renderer, impact)
    np.testing.assert_allclose(actual, expected, rtol=1.0e-12, atol=1.0e-5)


def test_primary_and_landing_share_one_final_accumulator(monkeypatch):
    from sensetwin.sensors.audio.pbr_engine.render.rigid import prepared

    renderer = make_renderer()
    primary = _impact(renderer, _observed(duration_s=0.08))
    landing_obs = _observed(duration_s=0.08)
    landing_obs = replace(landing_obs, mechanism_kind="curved_track_roll")
    landing_obs.events[0].event_role = "landing"
    landing = _impact(renderer, landing_obs)
    source = SimpleNamespace(primary=primary, landing=landing)
    calls = []
    original = prepared.PreparedImpact.render_into

    def recorded(self, renderer, audio):
        calls.append(id(audio))
        return original(self, renderer, audio)

    monkeypatch.setattr(prepared.PreparedImpact, "render_into", recorded)
    audio = _render_impacts(renderer, source, landing_obs.n_samples)
    assert len(calls) == 2 and len(set(calls)) == 1
