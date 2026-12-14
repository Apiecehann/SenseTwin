"""Posed track wrappers preserve immutable speed-bound metadata."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from sensetwin.sensors.audio.pbr_engine.physics.aperture_pose import (
    _PosedTrackGeometry,
)
from sensetwin.sensors.audio.pbr_engine.physics.posed_geometry import _TrackGeometry
from sensetwin.sensors.audio.pbr_engine.physics.posed_track import pose_track


def test_posed_track_geometry_forwards_cached_hold():
    poses = np.zeros((8, 7))
    poses[:, 6] = 1.0
    geometry = _TrackGeometry(
        pose_track(poses), np.arange(8) / 48_000.0,
        np.tile([1.0, 0.0, 0.0], (8, 1)), 48_000.0)
    aperture = SimpleNamespace(rotation=np.eye(3), translation=np.zeros(3))
    wrapper = _PosedTrackGeometry(aperture, geometry)

    assert wrapper.minimum_hold_steps == 8
    assert wrapper.minimum_hold_steps == geometry.minimum_hold_steps
