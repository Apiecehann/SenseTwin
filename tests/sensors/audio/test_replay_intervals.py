"""Pressure and Mel parity across live capture and bounded replay."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import wavfile

from sensetwin.learning.visualization.render_driver import (
    finalize_observation_render,
)
from sensetwin.learning.visualization.replay_intervals import replay_features
from sensetwin.learning.visualization.replay_observation import (
    _stream_records, save_observation_artifact,
)
from sensetwin.sensors.audio.automatic_contact_io import AutomaticContactBatch
from sensetwin.sensors.audio.online_pbr import OnlinePBR, _rebase
from sensetwin.sensors.audio.pbr_engine.physics.group.frames import (
    GroupObjectFrame,
)
from tests.sensors.audio.test_automatic_contact_points import _batch
from tests.sensors.audio.test_automatic_contact_substep_friction import (
    _arrays, _captures, _save_capture, _write_sidecar,
)
from tests.sensors.audio.test_online_pbr import DT, Observer

SHAPES = ((24, 5), (24, 5))


class Probe:
    """Carry pressure from measured friction across control boundaries."""

    def __init__(self, dtype):
        self.dtype = dtype
        self.level = dtype(0)

    def render_stream_window(self, scene):
        assert scene.n_samples == 480
        assert scene.group_objects == scene.group_object_frames[0].objects
        assert [f.time_s for f in scene.microphone_frames] == [0, DT]
        assert [f.time_s for f in scene.group_object_frames] == [0, DT]
        source, = scene.friction_sources
        self.level += self.dtype(sum(source.power_w))
        wave = np.full(scene.n_samples, self.level, self.dtype)
        return np.stack((wave, -wave)), {}


def _control(row):
    from sensetwin.sensors.audio.automatic_contact_io_reconstruct import motion

    row.time_s += 10
    row.member_motion["time_s"] = row.time_s
    for member in row.member_motion["members"]:
        member["time_s"] = row.time_s
    row.member_motion = motion(row.member_motion)
    row.shape_labels = dict(enumerate(row.shape_labels))
    points = _batch(6).contact_points
    forces, = _arrays([row])
    for name in ("sample_index", "sequence", "substep_index",
                 "substep_time_s"):
        points[name] = forces[name].copy()
    points["point_count"] = np.ones(6, np.int32)
    points["duration_s"] = np.full(6, DT / 6)
    return AutomaticContactBatch(
        **vars(row), contact_points=points, substep_forces=forces)


def _archive(path, rows):
    contacts, _ = _save_capture(path, rows)
    _write_sidecar(path / "contact_substeps.npz", rows)
    observer = Observer()
    objects = observer.objects()
    times = [i * DT for i in range(len(rows) + 1)]
    frames = tuple(GroupObjectFrame(t, objects) for t in times)
    mics = tuple(observer.microphone_frame(t) for t in times)
    scene = observer.observation(times[-1], 0, objects, frames, mics)
    source = path / "scene.npz"
    save_observation_artifact(
        scene, source, stream_records=_stream_records(scene),
        audio_blocks=iter(()))
    return source, contacts


def _live(rows, dtype):
    patches = []
    sensor = SimpleNamespace(
        cfg=SimpleNamespace(n_mels=24, n_frames=5),
        publish_pressure_features=patches.append)
    client = OnlinePBR(Observer(), (sensor, sensor), 0, Probe(dtype))
    results = []
    for row in rows:
        pressure = client.advance(row)
        repeated = client.advance(row)
        np.testing.assert_array_equal(pressure, repeated)
        assert len(patches) == 2 * (row.sample_index + 1)
        results.append((pressure, tuple(patches[-2:])))
    return results


def _equal(first, second):
    for a, b in zip(first, second, strict=True):
        np.testing.assert_array_equal(a[0], b[0], strict=True)
        np.testing.assert_array_equal(a[1], b[1], strict=True)


def test_causal_replay(tmp_path):
    rows = [_control(row) for row in _captures(3)]
    low = _live(rows, np.float32)
    source, contacts = _archive(tmp_path, rows)
    replay = list(replay_features(
        source, contacts, SHAPES, renderer=Probe(np.float32)))
    _equal(low, replay)
    prefix = _archive(tmp_path / "prefix", rows[:2])
    _equal(replay[:2], replay_features(
        *prefix, SHAPES, renderer=Probe(np.float32)))
    high = list(replay_features(
        source, contacts, SHAPES, renderer=Probe(np.float64)))
    _equal(_live(rows, np.float64), high)
    assert high[-1][0][0, 0] != low[-1][0][0, 0]
    target = tmp_path / "audio.wav"
    finalize_observation_render(
        source, target, automatic=contacts, renderer=Probe(np.float32))
    rate, actual = wavfile.read(target)
    assert rate == 48000
    wave = np.concatenate([item[0].T for item in low])
    np.testing.assert_array_equal(actual, np.rint(wave * 32767))


def test_point_clock_local_copy():
    row = _control(_captures(1)[0])
    local = _rebase(row, 10)
    times = local.contact_points["substep_time_s"]
    pairs = local.substep_forces["substep_time_s"]
    np.testing.assert_array_equal(times, pairs)
    assert times.max() < 0.011
    assert row.contact_points["substep_time_s"].min() > 10


def test_replay_refuses_unrelated_scene(tmp_path):
    from sensetwin.sensors.audio.automatic_contact_io import save_v6

    from tests.sensors.audio.test_automatic_contact_apply import cfg

    rows = [_control(_captures(1)[0])]
    source, contacts = _archive(tmp_path, rows)
    settings = cfg()
    settings.capture_substeps = True
    save_v6(settings, rows, contacts, source_observation_hash="wrong")
    with pytest.raises(ValueError, match="another observation"):
        next(replay_features(
            source, contacts, SHAPES, renderer=Probe(np.float32)))
