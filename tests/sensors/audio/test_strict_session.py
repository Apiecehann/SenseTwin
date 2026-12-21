"""Check transaction boundaries around the measured point solver."""

from dataclasses import asdict, replace
from itertools import islice
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio import strict_session as strict
from sensetwin.sensors.audio.online_pbr import SR, contact_renderer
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


@pytest.mark.parametrize('level', ['off', 'summary', 'trace'])
def test_transaction(tmp_path, monkeypatch, level):
    monkeypatch.setattr(strict, "render_measured_interval", _solver)
    renderer = strict.StrictRenderer(object(), level)
    rows = [_control(row) for row in _captures(3)]
    files = _archive(tmp_path, rows)
    sensors = Sensor(), Sensor()
    client = OnlinePBR(Observer(), sensors, 0, renderer)
    results = [_read(client, rows[0])]
    _reject(client, rows[1])
    results.extend(_read(client, row) for row in rows[1:])
    report = client.session.renderer.report
    if level == 'trace':
        assert len(report.result()['substeps']) == 18
    replay = replay_features(*files, SHAPES, renderer=renderer)
    _equal(results, replay)
    reset = OnlinePBR(Observer(), sensors, 0, renderer)
    _equal(results[:1], [_read(reset, rows[0])])


def _reject(client, row):
    sensors = client.sensors
    report = client.session.renderer.report
    opening = client.session.renderer.previous
    saved = tuple(s._data.mel_patch for s in sensors)
    sensors[1].fail = True
    with pytest.raises(RuntimeError, match="publication failed"):
        client.advance(row)
    sensors[1].fail = False
    assert client.session.renderer.report is report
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


def _recorded_sensor(mic):
    sensor = Sensor()
    settings = asdict(mic.model)
    sensor.cfg = SimpleNamespace(**vars(sensor.cfg),
                                 microphone_model=settings.pop("model"),
                                 microphone_overrides=settings)
    return sensor


def _recorded_client(reader, renderer, scene):
    observer = RecordedObserver(reader.cfg, scene)
    sensors = tuple(map(_recorded_sensor, scene.microphones))
    client = OnlinePBR(observer, sensors, scene.microphone_seed, renderer)
    observer.boundary = 1
    return client


def _recorded_live(source, reader, renderer):
    from sensetwin.learning.visualization.replay_intervals import (
        _scene, open_observation_artifact,
    )

    with open_observation_artifact(source) as opened:
        start = 0
        elapsed = 0.
        for row in reader.iter_batches():
            elapsed += row.duration_s
            stop = round(elapsed * SR)
            scene = _scene(opened, row.duration_s, start, stop)
            if start == 0:
                client = _recorded_client(reader, renderer, scene)
            client.observer.scene = scene
            wave = client.advance(row)
            assert wave.shape == (len(client.sensors), stop - start)
            assert client.session.position == stop
            yield wave, tuple(s._data.mel_patch for s in client.sensors)
            start = stop
        assert start == opened.n_samples


def _compare_streams(live, replay, limit=None):
    count = start = 0
    audible = False
    pairs = zip(live, replay, strict=True)
    try:
        for actual, expected in islice(pairs, limit):
            _equal((actual,), (expected,))
            audible |= bool(np.any(actual[0]))
            start += actual[0].shape[1]
            count += 1
    except Exception as error:
        error.add_note(f"window {count}, starting at sample {start}")
        raise
    assert audible
    return count


def _check_archive(source, contacts, renderer, limit=None):
    from sensetwin.sensors.audio.automatic_contact_io import (
        open_automatic_contacts,
    )

    reader = open_automatic_contacts(contacts)
    replay = replay_features(source, contacts, SHAPES, renderer=renderer)
    live = _recorded_live(source, reader, renderer)
    return _compare_streams(live, replay, limit)


def test_streaming_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(strict, "render_measured_interval", _solver)
    renderer = strict.StrictRenderer(object())
    files = _archive(tmp_path, [_control(row) for row in _captures(4)])
    assert _check_archive(*files, renderer, 2) == 2
    assert _check_archive(*files, renderer) == 4


def test_recorded_windows(monkeypatch):
    """Set SENSETWIN_POINT_AUDIO and optionally SENSETWIN_POINT_WINDOWS."""
    from sensetwin.sensors.audio.pbr_engine.physics import (
        radiation_batch, radiation_geometry_warp, radiation_warp,
    )

    root = os.getenv("SENSETWIN_POINT_AUDIO")
    if not root:
        pytest.skip("requires a recorded moving point scene")
    execute = radiation_batch.execute_window
    monkeypatch.setattr(radiation_warp, "_MIN_GPU_ELEMENTS", float("inf"))
    monkeypatch.setattr(radiation_geometry_warp, "_MIN_GPU_ELEMENTS",
                        float("inf"))
    monkeypatch.setattr(radiation_batch, "execute_window",
                        lambda tasks, **kw: execute(tasks, backend="numpy"))
    renderer = strict.StrictRenderer(contact_renderer().native_batch)
    source = Path(root) / "audio_observation.npz"
    contacts = Path(root) / "automatic_contacts.npz"
    limit = os.getenv("SENSETWIN_POINT_WINDOWS")
    if limit is None:
        _check_archive(source, contacts, renderer)
        return
    assert _check_archive(source, contacts, renderer, int(limit)) == int(limit)
