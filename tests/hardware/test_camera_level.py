"""A levelled camera: the pose written where the frame is read, and the arithmetic it is written from.

`CameraMount.frame = FRAME_ABSOLUTE` on a frame that moves is the one placement a static prim offset cannot express: the
camera rides the bind's *position* and keeps the orientation the mount states in the world's axes, so its world pose is a
function of where that frame is now and has to be written whenever the frame has moved. These tests carry the mechanism
without a simulation — a sensor that records the pose it is given, and a frame position that is just a function — and pin
what `level_camera` writes, that it writes nothing for a camera that is not levelled, that a mount which stops being
levelled stops being written, and that a levelled camera with no way to read its frame is refused rather than left with
the pose its prim was authored at.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from hardware.sensors.camera import (
    FRAME_ABSOLUTE,
    FRAME_RELATIVE,
    LEVEL_ATTRIBUTE,
    camera_orientation,
    install_level,
    level_camera,
)
from tasks.config_file import load_task_config

SHEET = Path(__file__).resolve().parents[2] / "examples" / "configs" / "move-cup.yml"
"""The sheet that states both shipped cameras. What is levelled below is one of those two mounts, so it is read there:
the tier carries no camera of its own for this file to describe (``docs/04-hardware`` §13)."""

_BY_NAME = {mount.name: mount for mount in load_task_config(SHEET).sensors.resolved_mounts()}
WRIST_CAMERA = _BY_NAME["wrist"]
SCENE_CAMERA = _BY_NAME["scene"]


class _Sensor:
    """The one half of a camera sensor ``level_camera`` uses: a world-space setter that records what it was given.

    A recording rather than a stage, because what a *backend* does with a world pose is its own business — the Newton
    camera turns it into a site offset inside its parent body, and the prim-reading one into USD xform ops — and the
    arithmetic this file is about is the pose, not the route. The route is measured on a real scene in
    ``tests/integration/test_camera_placement_scene.py``.
    """

    def __init__(self) -> None:
        self.written: tuple | None = None

    def set_world_poses(self, positions=None, orientations=None, env_ids=None, convention=None) -> None:
        self.written = (np.asarray(positions, float), np.asarray(orientations, float), convention)


def _at(height: float):
    """Returns a frame-position reader for one frame at ``(0.25, -0.5, height)`` [m], one row per environment."""
    return lambda: np.array([[0.25, -0.5, height], [0.25, -0.5, height]])


def test_a_camera_that_is_not_levelled_is_never_written():
    """The default path: one attribute lookup, no frame read, no write, and no pose invented for a camera that has one."""
    sensor = _Sensor()
    assert level_camera(sensor) is False
    assert sensor.written is None

    install_level(sensor, WRIST_CAMERA, frame_position=_at(1.0))
    assert level_camera(sensor) is False, "a relative mount is a constant offset under its bind, which the sim composes"
    install_level(sensor, SCENE_CAMERA, frame_position=_at(1.0))
    assert level_camera(sensor) is False, "and a world-fixed camera is a constant offset under the environment"
    assert sensor.written is None


def test_a_levelled_camera_is_written_at_the_frames_position_in_its_own_orientation():
    """The whole arithmetic: the frame's world position plus the mount's world-axis eye, and the mount's own rotation.

    The mount is the wrist camera — 8.4 mm along the hand's axis — bolted to a frame 1 m up, and what it is written to
    is that frame's position plus those 8.4 mm *in the world's axes*, with the rotation `camera_orientation` gives for
    the mount's stated ``forward``/``up``. Nothing of the frame's rotation enters it; that is what levelled means, and it
    is the half of the pose this function exists to keep out. One row per environment, because the frame stands
    somewhere different in each.
    """
    sensor = _Sensor()
    mount = replace(WRIST_CAMERA, frame=FRAME_ABSOLUTE)
    install_level(sensor, mount, frame_position=_at(1.0))
    assert level_camera(sensor) is True

    positions, orientations, convention = sensor.written
    assert positions.shape == (2, 3), "one row per environment, in the order the frame reader gave them"
    assert tuple(positions[0]) == pytest.approx((0.25, -0.5, 1.0 + mount.position[2]))
    assert tuple(positions[1]) == pytest.approx((0.25, -0.5, 1.0 + mount.position[2]))
    assert tuple(orientations[0]) == pytest.approx(camera_orientation(mount))
    assert tuple(orientations[1]) == pytest.approx(tuple(orientations[0])), "and the orientation is the same in each"
    assert convention == "opengl", "the convention the prim is authored in, so the quaternion is the camera's own"


def test_a_frame_that_moves_moves_the_camera_with_it():
    """Two frames, one position apart: the written pose moves by exactly that, which is what makes it a mount."""
    mount = replace(WRIST_CAMERA, frame=FRAME_ABSOLUTE)
    low, high = _Sensor(), _Sensor()
    install_level(low, mount, frame_position=_at(0.5))
    install_level(high, mount, frame_position=_at(0.75))
    level_camera(low)
    level_camera(high)
    assert high.written[0][0][2] - low.written[0][0][2] == pytest.approx(0.25)
    assert tuple(high.written[1][0]) == pytest.approx(tuple(low.written[1][0])), "and its orientation does not move"


def test_a_camera_that_stops_being_levelled_stops_being_written():
    """A stale mount on a sensor would keep placing a camera this run no longer declares — the silent failure."""
    sensor = _Sensor()
    install_level(sensor, replace(WRIST_CAMERA, frame=FRAME_ABSOLUTE), frame_position=_at(1.0))
    assert getattr(sensor, LEVEL_ATTRIBUTE, None) is not None
    install_level(sensor, replace(WRIST_CAMERA, frame=FRAME_RELATIVE), frame_position=_at(1.0))
    assert getattr(sensor, LEVEL_ATTRIBUTE, None) is None
    assert level_camera(sensor) is False


def test_a_levelled_camera_whose_frame_cannot_be_read_is_refused_rather_than_left_where_the_prim_put_it():
    """A levelled mount with no frame reader would keep the prim's authored pose — which is the *relative* composition."""
    sensor = _Sensor()
    with pytest.raises(ValueError, match="the frame's position has to be readable"):
        install_level(sensor, replace(WRIST_CAMERA, frame=FRAME_ABSOLUTE))
    assert getattr(sensor, LEVEL_ATTRIBUTE, None) is None
