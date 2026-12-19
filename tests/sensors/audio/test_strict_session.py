"""Check transaction boundaries around the measured point solver."""

from dataclasses import replace
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio import strict_session as strict
from sensetwin.sensors.audio.online_pbr import contact_renderer
from tests.sensors.audio.test_replay_intervals import (
    OnlinePBR, Observer, SHAPES, _archive, _captures, _control, _equal,
    replay_features,
)


class Sensor:
    cfg = SimpleNamespace(n_mels=24, n_frames=5)
    fail = False

    def __init__(self):
        self._data = SimpleNamespace(mel_patch=None)

    def publish_pressure_features(self, patch):
        self._data.mel_patch = patch
        if self.fail:
            raise RuntimeError("publication failed")


def _solver(batch, obs, *, previous, observation_start_s):
    binding, = obs.point_bindings
    assert obs.friction_sources
    assert len(obs.microphone_frames) == 2
    start = round(observation_start_s * 48000)
    assert start == (previous.verified.span.stop if previous else 0)
    assert start == binding.sample_index * 480
    return tuple(_step(start + i * 80) for i in range(len(binding.clock)))


def _step(start):
    wave = np.full(80, start + 1.)
    pressure = {(0, "right"): -wave, (0, "left"): wave}
    step = SimpleNamespace(span=slice(start, start + 80), pressure=pressure)
    return SimpleNamespace(verified=step)


def _read(client, row):
    wave = client.advance(row)
    np.testing.assert_array_equal(client.advance(row), wave)
    assert wave[0, 0] > 0
    return wave, tuple(s._data.mel_patch for s in client.sensors)


def test_transaction(tmp_path, monkeypatch):
    monkeypatch.setattr(strict, "render_measured_interval", _solver)
    renderer = strict.StrictRenderer(object())
    rows = [_control(row) for row in _captures(3)]
    files = _archive(tmp_path, rows)
    sensors = Sensor(), Sensor()
    client = OnlinePBR(Observer(), sensors, 0, renderer)
    results = [_read(client, rows[0])]
    _reject(client, rows[1])
    results.extend(_read(client, row) for row in rows[1:])
    replay = replay_features(*files, SHAPES, renderer=renderer)
    _equal(results, replay)
    reset = OnlinePBR(Observer(), sensors, 0, renderer)
    _equal(results[:1], [_read(reset, rows[0])])


def _reject(client, row):
    sensors = client.sensors
    opening = client.session.renderer.previous
    saved = tuple(s._data.mel_patch for s in sensors)
    sensors[1].fail = True
    with pytest.raises(RuntimeError, match="publication failed"):
        client.advance(row)
    sensors[1].fail = False
    assert client.session.renderer.previous is opening
    assert client.session.position == 480
    assert client.index == 0
    assert saved == tuple(s._data.mel_patch for s in sensors)


def test_requires_points():
    renderer = strict.StrictRenderer(object())
    client = OnlinePBR(Observer(), (Sensor(), Sensor()), 0, renderer)
    row = _control(_captures(1)[0])
    with pytest.raises(ValueError, match="point"):
        client.advance(replace(row, contact_points=None))
    assert client.session.position == 0
    assert client.session.renderer.previous is None


def test_requires_complete_pressure():
    keys = (0, "left"), (0, "right")
    with pytest.raises(ValueError, match="incomplete"):
        strict._pressure((_step(0),), keys, 0, 160)
    with pytest.raises(ValueError, match="nonconsecutive"):
        strict._pressure((_step(1),), keys, 0, 80)
    with pytest.raises(ValueError, match="microphones"):
        strict._pressure((_step(0),), keys[:1], 0, 80)


class RecordedObserver:
    def __init__(self, cfg, scene):
        self.contacts = cfg
        self.scene = scene
        self.boundary = 0

    def objects(self):
        return self.scene.group_object_frames[self.boundary].objects

    def microphone_frame(self, t):
        frame = self.scene.microphone_frames[self.boundary]
        assert frame.time_s == t
        return frame

    def observation(self, dt, seed, objects, frames, mics):
        return replace(self.scene, group_objects=objects,
                       group_object_frames=frames, microphone_frames=mics)


def _recorded_live(source, reader, renderer):
    from sensetwin.learning.visualization.replay_intervals import (
        _scene, open_observation_artifact,
    )

    with open_observation_artifact(source) as opened:
        start = 0
        for row in reader.iter_batches():
            stop = start + round(row.duration_s * 48000)
            scene = _scene(opened, row.duration_s, start, stop)
            if start == 0:
                observer = RecordedObserver(reader.cfg, scene)
                sensors = Sensor(), Sensor()
                client = OnlinePBR(observer, sensors, 0, renderer)
                observer.boundary = 1
            observer.scene = scene
            wave = client.advance(row)
            yield wave, tuple(s._data.mel_patch for s in sensors)
            start = stop


def test_three_recorded_windows(monkeypatch):
    """Set SENSETWIN_POINT_AUDIO to the three-window capture directory."""
    from sensetwin.sensors.audio.automatic_contact_io import (
        open_automatic_contacts,
    )
    from sensetwin.sensors.audio.pbr_engine.physics import radiation_batch

    root = os.getenv("SENSETWIN_POINT_AUDIO")
    if not root:
        pytest.skip("requires a recorded moving point scene")
    execute = radiation_batch.execute_window
    monkeypatch.setattr(radiation_batch, "execute_window",
                        lambda tasks, **kw: execute(tasks, backend="numpy"))
    renderer = strict.StrictRenderer(contact_renderer().native_batch)
    source = Path(root) / "audio_observation.npz"
    contacts = Path(root) / "automatic_contacts.npz"
    reader = open_automatic_contacts(contacts)
    replay = list(replay_features(source, contacts, SHAPES, renderer=renderer))
    assert len(replay) == 3
    assert any(np.any(wave) for wave, _ in replay)
    _equal(replay, _recorded_live(source, reader, renderer))
