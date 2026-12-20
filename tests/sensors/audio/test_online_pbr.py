"""Live PBR and pressure-only causal feature tests."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.online_pbr import CausalMel, OnlinePBR
from sensetwin.sensors.audio.pbr_engine.core.microphone import (
    MicrophoneFrame, MicrophonePose, MicrophoneSpec,
)
from tests.sensors.audio.automatic_contact_fixtures import DT, batch
from tests.sensors.audio.test_automatic_contact_apply import (
    cfg, member, observation,
)


class Observer:
    contacts = cfg()
    mics = (MicrophoneSpec("left"), MicrophoneSpec("right"))

    def objects(self):
        return member("A"), member("B")

    def microphone_frame(self, t):
        return MicrophoneFrame(t, (MicrophonePose(), MicrophonePose()))

    def observation(self, dt, seed, objects, frames, mics):
        return replace(
            observation(objects), duration_s=dt, n_samples=round(dt * 48000),
            events=[], group_object_frames=frames, microphones=self.mics,
            microphone_frames=mics)


class Renderer:
    exposes_pressure_pa = True

    def render_stream_window(self, obs):
        assert obs.group_auto_measured
        return np.array([np.ones(obs.n_samples), np.zeros(obs.n_samples)]), {}


def test_stream():
    patches = []
    sensor = SimpleNamespace(
        cfg=SimpleNamespace(n_mels=64, n_frames=16),
        publish_pressure_features=patches.append)
    client = OnlinePBR(Observer(), (sensor, sensor), 0, Renderer())
    with pytest.raises(RuntimeError, match="solved"):
        client.advance(None)
    for index in (0, 0, 1):
        current = batch(index, time_s=(index + 1) * DT)
        current.shape_labels = dict(enumerate(current.shape_labels))
        client.advance(current)
    assert len(patches) == 4
    assert client.session.position == 960
    assert patches[2].max() > -8.0
    assert -8.0 < patches[3].max() < patches[2].max()
    with pytest.raises(ValueError, match="nonconsecutive"):
        client.advance(batch(3))


def test_overlap():
    wave = np.random.default_rng(7).normal(size=4800)
    full = CausalMel(64, 16).push(wave)
    split = CausalMel(64, 16)
    for part in np.split(wave, [74, 532, 2410]):
        patch = split.push(part)
    np.testing.assert_allclose(patch, full)


def test_impact_in_second_interval_uses_sampled_end_pose():
    from tests.sensors.audio.automatic_contact_v4_fixtures import capture
    from tests.sensors.audio.test_automatic_contact_v5_motion_impacts import (
        moving, motion_record,
    )

    patches = []
    sensor = SimpleNamespace(
        cfg=SimpleNamespace(n_mels=64, n_frames=16),
        publish_pressure_features=patches.append)
    client = OnlinePBR(Observer(), (sensor, sensor), 0, Renderer())
    client.publish_initial()
    assert patches[0].max() == -8.0
    for row in (capture(0, member_motion=motion_record(0.0)), moving(1)):
        row.shape_labels = dict(enumerate(row.shape_labels))
        client.advance(row)
    assert client.events == 1



def test_episode_origin_does_not_mutate_saved_substeps():
    from sensetwin.sensors.audio.automatic_contact_io import (
        AutomaticContactBatch,
    )
    from sensetwin.sensors.audio.online_pbr import _rebase
    values = vars(batch(0, time_s=10.01))
    times = np.array([10.004, 10.005])
    row = AutomaticContactBatch(
        **values, substep_forces={"substep_time_s": times})
    local = _rebase(row, 10)
    assert local.time_s == pytest.approx(DT)
    np.testing.assert_allclose(local.substep_forces["substep_time_s"],
                               [0.004, 0.005])
    np.testing.assert_allclose(times, [10.004, 10.005])


def _unequal_intervals(delay):
    import time

    patches = []
    sensor = SimpleNamespace(
        cfg=SimpleNamespace(n_mels=64, n_frames=16),
        publish_pressure_features=patches.append)
    client = OnlinePBR(Observer(), (sensor, sensor), 0, Renderer())
    elapsed = 0.0
    widths = []
    for i, samples in enumerate((480.3, 240.3, 720.3)):
        dt = samples / 48000
        elapsed += dt
        row = batch(i, time_s=elapsed, duration=dt)
        row.shape_labels = dict(enumerate(row.shape_labels))
        time.sleep(delay)
        widths.append(client.advance(row).shape[-1])
    assert widths == [480, 241, 720]
    assert client.session.position == 1441
    return patches


def test_unequal_intervals_ignore_wall_clock_delay():
    np.testing.assert_array_equal(
        _unequal_intervals(0.0), _unequal_intervals(0.01))
