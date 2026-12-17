"""Prepared authored group and timeline listener parity."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from fixtures import make_renderer
from sensetwin.sensors.audio.pbr_engine.core.acoustic_frame import AcousticFrame
from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR, SR
from sensetwin.sensors.audio.pbr_engine.core.microphone import (
    MicrophoneFrame, MicrophonePose, MicrophoneSpec,
)
from sensetwin.sensors.audio.pbr_engine.render import spatial
from sensetwin.sensors.audio.pbr_engine.render.prepared import (
    prepare_source_plan,
)
from test_group_render import _authored_observation, _switch_observation
from test_prepared_rigid import _legacy, _pose


def _with_listeners(obs, count=2):
    specs = tuple(MicrophoneSpec(f"mic_{index}", _pose(1.0 + index))
                  for index in range(count))
    poses = tuple(spec.pose for spec in specs)
    frames = (MicrophoneFrame(0.0, poses),
              MicrophoneFrame(obs.duration_s, poses))
    events = [replace(event, position_m=(0.0, 0.0, 0.0))
              for event in obs.events]
    return replace(obs, events=events, microphones=specs,
                   microphone_frames=frames)


@pytest.mark.parametrize("kind", ["assembly_impact", "group_impact"])
def test_authored_single_group_listener_matches_legacy(monkeypatch, kind):
    from sensetwin.sensors.audio.pbr_engine.render import group

    renderer = make_renderer()
    obs = _with_listeners(_authored_observation(kind))
    calls = {"compile": 0}
    compile_group = group.authored_group_plan

    def counted_compile(*args):
        calls["compile"] += 1
        return compile_group(*args)

    monkeypatch.setattr(group, "authored_group_plan", counted_compile)
    actual, actual_meta = spatial.render_spatial_48k(renderer, obs)
    assert calls["compile"] == 1
    expected, expected_meta = _legacy(monkeypatch, renderer, obs)
    np.testing.assert_array_equal(actual, expected)
    assert actual_meta == expected_meta


def test_group_contact_keeps_transformed_group_position():
    renderer = make_renderer()
    obs = _with_listeners(_authored_observation("group_impact"), 1)
    obs = replace(obs, acoustic_frame=AcousticFrame((3.0, 0.0, 0.0)))
    obs.events[0].position_m = (4.0, 0.0, 0.0)
    obs.microphones = (MicrophoneSpec("mic", _pose(4.0)),)
    obs.microphone_frames = (
        MicrophoneFrame(0.0, (_pose(4.0),)),
        MicrophoneFrame(obs.duration_s, (_pose(4.0),)),
    )
    grouped = spatial._group_observation(obs, obs.acoustic_frame)
    plan = prepare_source_plan(renderer, grouped)
    contact = plan.prepared.prepared.impact.contacts[0]
    assert contact.position_m == (1.0, 0.0, 0.0)
    assert plan.prepared.prepared.radiation[1][0].coordinate_frame == "group"
    plan.close()


def test_group_direct_radiation_uses_group_space_delay(monkeypatch):
    renderer = make_renderer()
    from sensetwin.sensors.audio.pbr_engine.render import group_prepared

    monkeypatch.setattr(
        group_prepared, "_render_banks_into", lambda *_args: None)

    def direct(distance):
        obs = _with_listeners(_authored_observation("group_impact"), 1)
        obs = replace(obs, acoustic_frame=AcousticFrame((3.0, 0.0, 0.0)))
        obs.events[0].position_m = (3.0 + distance, 0.0, 0.0)
        obs.events[0].energy_j = 1.0e-9
        pose = MicrophonePose((3.0, 0.0, 0.0))
        obs.microphones = (MicrophoneSpec("mic", pose),)
        obs.microphone_frames = (
            MicrophoneFrame(0.0, (pose,)),
            MicrophoneFrame(obs.duration_s, (pose,)),
        )
        pcm, _ = spatial.render_spatial_48k(renderer, obs)
        return pcm[0]

    near, far = direct(1.0), direct(2.0)
    near_at = np.flatnonzero(
        np.abs(near) > np.max(np.abs(near)) * 1.0e-6)[0]
    far_at = np.flatnonzero(
        np.abs(far) > np.max(np.abs(far)) * 1.0e-6)[0]
    delay = round(SR / C_AIR)
    assert near_at >= round(0.005 * SR)
    assert abs((far_at - near_at) - delay) <= 2
    assert np.max(np.abs(far)) < np.max(np.abs(near))


def test_group_timeline_prepares_each_interval_once(monkeypatch):
    from sensetwin.sensors.audio.pbr_engine.render import group_timeline

    renderer = make_renderer()
    obs = _with_listeners(_switch_observation("ab"))
    calls = {"pulse": 0, "bank": 0, "compile": 0}
    compile_timeline = group_timeline.compile_authored_timeline
    prepare = renderer._prepare_principled_pulses
    batch = renderer.native_batch

    def counted_prepare(*args):
        calls["pulse"] += 1
        return prepare(*args)

    class BatchSpy:
        def run(self, jobs):
            calls["bank"] += sum(int(job.kind) == 2 for job in jobs)
            return batch.run(jobs)

    def counted_compile(*args):
        calls["compile"] += 1
        return compile_timeline(*args)

    monkeypatch.setattr(
        group_timeline, "compile_authored_timeline", counted_compile)
    monkeypatch.setattr(renderer, "_prepare_principled_pulses", counted_prepare)
    renderer.native_batch = BatchSpy()
    actual, actual_meta = spatial.render_spatial_48k(renderer, obs)
    assert calls["compile"] == 1
    assert calls["pulse"] == 2
    assert calls["bank"] == 12
    expected, expected_meta = _legacy(monkeypatch, renderer, obs)
    np.testing.assert_array_equal(actual, expected)
    assert actual_meta == expected_meta


def test_timeline_validation_follows_measured_ownership(monkeypatch):
    from sensetwin.sensors.audio.pbr_engine.render import group_timeline
    from sensetwin.sensors.audio.pbr_engine.physics.group import (
        GroupObjectFrame,
    )

    obs = _with_listeners(_switch_observation("ab"))
    calls = []

    def observed(*args, **kwargs):
        calls.append(kwargs["validate_geometry"])
        return object()

    monkeypatch.setattr(group_timeline, "compile_group_timeline", observed)
    frame = GroupObjectFrame(obs.events[0].time_s, obs.group_objects)
    group_timeline.compile_authored_timeline(
        replace(obs, group_auto_measured=True, group_object_frames=(frame,),
                contact_mu=.35))
    group_timeline.compile_authored_timeline(
        replace(obs, group_auto_measured=False))
    assert calls == [False, True]


def test_timeline_intervals_do_not_share_pulse_storage():
    renderer = make_renderer()
    obs = _with_listeners(_switch_observation("ab"), 1)
    plan = prepare_source_plan(renderer, obs)
    first, second = plan.prepared.intervals
    assert first.pulses is not second.pulses
    assert not np.shares_memory(first.pulses, second.pulses)
    assert not first.pulses.flags.writeable
    assert not second.pulses.flags.writeable
    plan.close()


def test_short_clip_remains_sample_aligned():
    renderer = make_renderer()
    obs = _with_listeners(_authored_observation("group_impact"), 1)
    cut = int(0.02 * SR)
    short = replace(
        obs, duration_s=cut / SR, n_samples=cut,
        power_w_48k=np.ones(cut),
        microphone_frames=(
            MicrophoneFrame(0.0, tuple(spec.pose for spec in obs.microphones)),
            MicrophoneFrame(cut / SR,
                            tuple(spec.pose for spec in obs.microphones)),
        ))
    pcm, meta = spatial.render_spatial_48k(renderer, short)
    assert pcm.shape == (1, cut)
    assert meta["channels"][0]["pressure_budget"]["clipped"] is False
