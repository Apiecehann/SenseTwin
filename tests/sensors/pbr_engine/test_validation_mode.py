"""Debug/release validation and trusted pose-track boundaries."""

from __future__ import annotations

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.validation import (
    set_validation_mode, validation_enabled,
)
from sensetwin.sensors.audio.pbr_engine.physics.posed_track import (
    pose_track, pose_tracks, trusted_pose_track, trusted_pose_tracks,
)


@pytest.fixture(autouse=True)
def _restore_mode():
    original = validation_enabled()
    yield
    set_validation_mode("debug" if original else "release")


def test_debug_mode_validates_public_pose_track():
    set_validation_mode("debug")
    with pytest.raises(ValueError, match="shape"):
        pose_track(np.zeros((2, 6)))


def test_release_mode_skips_public_pose_validation():
    set_validation_mode("release")
    track = pose_track(np.zeros((2, 6)))
    assert track.shape == (2, 6)
    assert not track.flags.writeable


def test_trusted_track_is_a_read_only_view_without_copy():
    source = np.zeros((4, 7), dtype=np.float64)
    track = trusted_pose_track(source)
    assert track.dtype == np.float64
    assert np.shares_memory(track, source)
    assert not track.flags.writeable


def test_trusted_tracks_reuse_existing_float64_views():
    source = np.zeros((4, 7), dtype=np.float64)
    source[:, 6] = 1.0
    tracks = trusted_pose_tracks((source[:2], source[2:]), 2)
    assert np.shares_memory(tracks[0], source)
    assert np.shares_memory(tracks[1], source)
    assert all(not track.flags.writeable for track in tracks)


def test_trusted_construction_skips_public_validation(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "sensetwin.sensors.audio.pbr_engine.physics.posed_track."
        "validate_pose_track", lambda value: calls.append(value))
    source = np.zeros((4, 7))
    pose_tracks((source[:2], source[2:]), 2)
    assert len(calls) == 2
    calls.clear()
    trusted_pose_tracks((source[:2], source[2:]), 2)
    assert calls == []


def test_validation_mode_rejects_unknown_values():
    with pytest.raises(ValueError, match="debug or release"):
        set_validation_mode("unknown")
