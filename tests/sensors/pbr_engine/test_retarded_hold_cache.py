"""Retarded speed bounds reuse immutable pose hold metadata."""

from __future__ import annotations

import numpy as np

from sensetwin.sensors.audio.pbr_engine.physics import retarded_time
from sensetwin.sensors.audio.pbr_engine.physics.posed_geometry import (
    _TrackGeometry,
)
from sensetwin.sensors.audio.pbr_engine.physics.posed_track import pose_track


def _geometry():
    poses = np.zeros((8, 7))
    poses[:, 6] = 1.0
    track = pose_track(poses)
    times = np.arange(8) / 48_000.0
    world = np.tile([1.0, 0.0, 0.0], (8, 1))
    return _TrackGeometry(track, times, world, 48_000.0)


def test_minimum_hold_is_cached_on_geometry(monkeypatch):
    geometry = _geometry()
    calls = []
    original = retarded_time._minimum_hold_steps

    def counted(track):
        calls.append(track.shape)
        return original(track)

    monkeypatch.setattr(retarded_time, "_minimum_hold_steps", counted)
    assert geometry.minimum_hold_steps == 8
    assert geometry.minimum_hold_steps == 8
    assert calls == [(8, 7)]


def test_held_pose_rotation_is_not_mistaken_for_zoh():
    poses = np.zeros((8, 7))
    poses[:, 6] = 1.0
    poses[4:, 3] = np.sin(0.1)
    poses[4:, 6] = np.cos(0.1)
    geometry = _TrackGeometry(
        pose_track(poses), np.arange(8) / 48_000.0,
        np.tile([1.0, 0.0, 0.0], (8, 1)), 48_000.0)
    assert geometry.minimum_hold_steps == 1


def test_maximum_speed_uses_supplied_hold_without_rescan(monkeypatch):
    def forbidden(_track):
        raise AssertionError("cached hold must not rescan the track")

    monkeypatch.setattr(retarded_time, "_minimum_hold_steps", forbidden)
    track = np.zeros((2, 4, 3))
    track[:, 2:, 0] = 0.02
    assert retarded_time._maximum_speed(track, 48_000.0, 2) == 480.0


def test_local_hold_does_not_hide_continuous_motion():
    track = np.zeros((2, 5, 3))
    track[0, 2:, 0] = 0.0001
    track[1, :, 0] = np.arange(5) * 0.001
    assert retarded_time._maximum_speed(track, 48_000.0, 2) == 48.0
