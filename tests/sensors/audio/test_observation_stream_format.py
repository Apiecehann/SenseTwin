"""Bounded v5 sample storage preserves bytes without history-sized metadata."""
from __future__ import annotations

from io import StringIO
import json
from pathlib import Path
import tempfile
import tracemalloc
from zipfile import ZipFile

import numpy as np
import pytest

from sensetwin.learning.visualization import replay_audio, replay_observation
from sensetwin.learning.visualization import observation_writer
from sensetwin.learning.visualization.observation_writer import (
    ObservationArtifactWriter, _audio_blocks,
)
from sensetwin.learning.visualization.observation_reader import (
    open_observation_artifact,
)
from sensetwin.learning.visualization.observation_stream import (
    OrderedStreamReader,
)
from tests.sensors.audio.test_replay_audio import observation


def _save(source, path):
    replay_audio.save_observation_artifact(
        source, path, stream_records=iter(
            replay_observation._stream_records(source)),
        audio_blocks=iter(_audio_blocks(source)))


def _source(seconds, fields):
    source = observation()
    source.duration_s = seconds
    source.n_samples = round(seconds * 48000)
    for name, values in fields.items():
        setattr(source, name, values)
    return source


def test_multiple_shapes_and_dtypes_round_trip_bytes_across_windows(tmp_path):
    n = 96000
    source = _source(2.0, {
        "load_n_48k": np.arange(2 * n, dtype=">f4").reshape(2, n),
        "submerged_mask_48k": (np.arange(n) % 3 == 0),
        "seam_state_48k": np.arange(n, dtype=np.int8) - 120,
    })
    path = tmp_path / "mixed.npz"
    _save(source, path)
    with ZipFile(path) as archive:
        assert len([name for name in archive.namelist()
                    if name.startswith("streams/")]) == 3
        assert all(archive.getinfo(name).compress_type == 0
                   for name in archive.namelist()
                   if name.startswith("streams/"))
    with open_observation_artifact(path, pre_roll_s=0.5,
                                   tail_s=0.5) as reader:
        windows = list(reader.iter_windows())
    for name in ("load_n_48k", "submerged_mask_48k", "seam_state_48k"):
        expected = getattr(source, name)
        for window in windows:
            first = window.pre_roll_start_sample
            last = window.tail_stop_sample
            actual = getattr(window.observation, name)
            assert actual.dtype == expected.dtype
            assert actual.flags.c_contiguous
            assert actual.tobytes() == expected[..., first:last].tobytes()


@pytest.mark.parametrize("microphone_count", (0, 2))
def test_reader_reports_declared_channel_count(tmp_path, microphone_count):
    source = _source(0.1, {})
    if microphone_count == 0:
        source.microphones = ()
        source.microphone_frames = ()
    path = tmp_path / "channels.npz"
    _save(source, path)
    with open_observation_artifact(path, tail_s=0) as reader:
        assert reader.channel_count == max(1, microphone_count)
        assert reader.channel_count == max(1, len(reader.scene.microphones))


def test_window_microphone_frames_bracket_listener_domain(tmp_path):
    from sensetwin.sensors.audio.pbr_engine.render.listener import (
        build_listener_track,
    )
    from sensetwin.sensors.audio.pbr_engine.physics.group.frames import (
        GroupObjectFrame,
    )

    source = _source(2.0, {})
    source.group_object_frames = tuple(
        GroupObjectFrame(index / 10, ()) for index in range(21))
    path = tmp_path / "microphone-windows.npz"
    _save(source, path)
    with open_observation_artifact(path, core_s=0.5, pre_roll_s=0.2,
                                   tail_s=0.2) as reader:
        windows = tuple(reader.iter_windows())
    window = windows[1].observation
    assert window.group_object_frames[0].time_s == 0.0
    assert all(frame.time_s >= 0.0
               for frame in window.group_object_frames)
    assert window.microphone_frames[0].time_s <= 0.0
    assert window.microphone_frames[-1].time_s >= window.duration_s
    track = build_listener_track(
        window.microphones, window.microphone_frames, window.n_samples,
        window.duration_s)
    assert len(track.contexts) == 2
    assert all(context.positions.shape == (window.n_samples, 3)
                for context in track.contexts)


def _stream_reader(kinds, count):
    rows = ({"kind": kind, "value": {"time_s": index / 10}}
            for kind in kinds for index in range(count))
    source = StringIO("".join(json.dumps(row) + "\n" for row in rows))
    return OrderedStreamReader(source, None)


@pytest.mark.parametrize("count", (20, 2000))
@pytest.mark.parametrize("kinds", (
    ("frame", "microphone"),
    ("droplet", "event", "frame", "microphone"),
))
def test_grouped_stream_buffers_do_not_grow_with_episode(count, kinds):
    reader = _stream_reader(kinds, count)
    frames = reader.frames(0, 4800)
    microphones = reader.microphone_frames(0, 4800)
    assert len(frames) == 1
    assert [row["time_s"] for row in microphones] == [0.0, 0.1]
    assert len(reader.buffers["frame"]) == 1
    assert len(reader.buffers["microphone"]) == 1


def test_stream_cursors_advance_across_windows():
    reader = _stream_reader(("frame", "microphone"), 4)
    assert reader.frames(0, 4800)[0]["time_s"] == 0.0
    assert reader.microphone_frames(0, 4800)[0]["time_s"] == 0.0
    assert reader.frames(4800, 9600)[0]["time_s"] == 0.1
    rows = reader.microphone_frames(4800, 9600)
    assert [row["time_s"] for row in rows] == [0.0, 0.1, 0.2]
    assert reader.frames(9600, 14400)[0]["time_s"] == 0.2
    rows = reader.microphone_frames(9600, 14400)
    assert [row["time_s"] for row in rows] == [0.1, 0.2, 0.3]
    assert len(reader.buffers["frame"]) == 1
    assert len(reader.buffers["microphone"]) == 1


def test_microphone_cursor_keeps_previous_and_pending_coverage():
    reader = _stream_reader(("frame", "microphone"), 4)
    reader.frames(0, 4800)
    assert reader.microphone_frames(0, 4800)[0]["time_s"] == 0.0
    rows = reader.microphone_frames(4800, 9600)
    assert [row["time_s"] for row in rows] == [0.0, 0.1, 0.2]


def test_audio_member_count_and_peak_memory_do_not_grow(tmp_path):
    peaks = {}
    members = {}
    for seconds in (18, 180):
        n = seconds * 48000
        source = _source(seconds, {
            "load_n_48k": np.ones((2, n), dtype=np.float32),
        })
        path = tmp_path / f"duration-{seconds}.npz"
        tracemalloc.start()
        try:
            _save(source, path)
            with ZipFile(path) as archive:
                members[seconds] = len(archive.namelist())
            with open_observation_artifact(path) as reader:
                next(reader.iter_windows())
            peaks[seconds] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    assert members == {18: 4, 180: 4}
    assert peaks[180] < peaks[18] + 8 * 1024 * 1024


def test_stream_record_ndarray_fails_without_publishing(tmp_path):
    source = observation()
    path = tmp_path / "invalid.npz"
    records = iter((("event", {"time_s": 0.25,
                              "samples": np.arange(2)}),))
    with pytest.raises(
            ValueError,
            match="stream records cannot contain arrays; "
                  "use fixed scene or telemetry"):
        replay_audio.save_observation_artifact(
            source, path, stream_records=records, audio_blocks=iter(()))
    assert not path.exists()
    assert list(tmp_path.iterdir()) == []


def test_writer_only_creates_atomic_output_temporary(tmp_path, monkeypatch):
    source = _source(0.1, {
        "load_n_48k": np.arange(2 * 4800, dtype=np.float32).reshape(2, 4800),
    })
    path = tmp_path / "streamed.npz"
    created = []
    named_temporary = observation_writer.NamedTemporaryFile

    def track_temporary(*args, **kwargs):
        temporary = named_temporary(*args, **kwargs)
        created.append(Path(temporary.name))
        return temporary

    def reject_temporary(*args, **kwargs):
        pytest.fail("writer created a history-sized temporary spool")

    monkeypatch.setattr(
        observation_writer, "NamedTemporaryFile", track_temporary)
    monkeypatch.setattr(tempfile, "TemporaryFile", reject_temporary)
    with ObservationArtifactWriter(path, source) as writer:
        assert list(tmp_path.iterdir()) == created
        writer.write_streams(iter(
            replay_observation._stream_records(source)))
        writer.write_audio_blocks(iter(_audio_blocks(source)))
        assert list(tmp_path.iterdir()) == created
    assert path.exists()
    assert list(tmp_path.iterdir()) == [path]


def test_audio_blocks_reject_noncontiguous_fields_before_copy(tmp_path):
    source = _source(0.1, {
        "load_n_48k": np.arange(2 * 4800, dtype=np.float32).reshape(
            2, 4800)[:, ::2],
    })
    source.n_samples = source.load_n_48k.shape[-1]
    source.duration_s = source.n_samples / 48000.0
    path = tmp_path / "noncontiguous.npz"
    with pytest.raises(ValueError, match="C-contiguous"):
        _save(source, path)
    assert not path.exists()
    assert list(tmp_path.iterdir()) == []


def test_seek_overlaps_previous_read_and_nonmonotonic_fails(tmp_path):
    source = _source(4.0, {
        "load_n_48k": np.arange(4 * 48000, dtype=np.int16),
    })
    path = tmp_path / "seek.npz"
    _save(source, path)
    with open_observation_artifact(path) as reader:
        first = reader.stream_window("load_n_48k", 24000, 72000)
        second = reader.stream_window("load_n_48k", 48000, 96000)
        assert first.tobytes() == source.load_n_48k[24000:72000].tobytes()
        assert second.tobytes() == source.load_n_48k[48000:96000].tobytes()
        with pytest.raises(ValueError, match="monotonic and overlap"):
            reader.stream_window("load_n_48k", 0, 48000)
        with pytest.raises(ValueError, match="monotonic and overlap"):
            reader.stream_window("load_n_48k", 120000, 144000)


def test_direct_read_cannot_materialize_an_entire_long_episode(tmp_path):
    source = _source(18.0, {
        "load_n_48k": np.ones(18 * 48000, dtype=np.float32),
    })
    path = tmp_path / "long.npz"
    _save(source, path)
    with open_observation_artifact(path) as reader:
        with pytest.raises(ValueError, match="8s limit"):
            reader.stream_window("load_n_48k", 0, source.n_samples)


@pytest.mark.parametrize("kwargs", (
    {"core_s": 4.0, "pre_roll_s": 2.0, "tail_s": 3.0},
    {"core_s": float("nan")},
))
def test_unbounded_window_duration_fails_before_materialization(
        tmp_path, kwargs):
    source = observation()
    path = tmp_path / "unbounded.npz"
    _save(source, path)
    with pytest.raises(ValueError, match="window"):
        open_observation_artifact(path, **kwargs)


@pytest.mark.parametrize("version", [3, 4])
def test_legacy_archive_fails_fast(tmp_path, version):
    path = tmp_path / "old.npz"
    _save(observation(), path)
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        arrays = archive.read("arrays.npz")
        streams = archive.read("streams.jsonl")
    manifest["version"] = version
    with ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        archive.writestr("arrays.npz", arrays)
        archive.writestr("streams.jsonl", streams)
    with pytest.raises(ValueError, match="unsupported.*format"):
        open_observation_artifact(path)
