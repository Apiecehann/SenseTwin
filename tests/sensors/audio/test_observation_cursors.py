"""Compressed observation cursors advance independently and close together."""

from zipfile import ZipFile

import pytest

from sensetwin.learning.visualization.observation_reader import (
    open_observation_artifact,
)
from tests.sensors.audio.test_replay_audio import _artifact


@pytest.fixture
def record_handles(monkeypatch):
    handles = []
    original = ZipFile.open

    def reject_seek(*args):
        pytest.fail("compressed record cursor was repositioned")

    def track(archive, name, mode="r", *args, **kwargs):
        handle = original(archive, name, mode, *args, **kwargs)
        if name == "streams.jsonl" and mode == "r":
            handles.append(handle)
            monkeypatch.setattr(handle, "seek", reject_seek)
        return handle

    monkeypatch.setattr(ZipFile, "open", track)
    return handles


def test_sparse_overlapping_windows_do_not_seek(tmp_path, record_handles):
    path = _artifact(tmp_path)
    with open_observation_artifact(
            path, core_s=.25, pre_roll_s=.125, tail_s=0) as reader:
        scenes = [window.observation for window in reader.iter_windows()]
        assert len(record_handles) == 4
        assert [len(s.events) for s in scenes] == [0, 1, 0, 0, 0, 0, 0, 0]
        assert all(len(s.microphone_frames) == 2 for s in scenes)
        assert all(not s.droplet_events for s in scenes)
    assert all(handle.closed for handle in record_handles)


def test_invalid_scene_closes_cursors(tmp_path, record_handles, monkeypatch):
    from sensetwin.learning.visualization import observation_reader

    def fail(*args):
        raise ValueError("invalid scene")

    path = _artifact(tmp_path)
    monkeypatch.setattr(observation_reader, "_restore_observation", fail)
    with pytest.raises(ValueError, match="invalid scene"):
        open_observation_artifact(path)
    assert len(record_handles) == 4
    assert all(handle.closed for handle in record_handles)
