"""Real hardware exposes one tactile image, wrapped once per control cycle."""

from __future__ import annotations

import numpy as np

from real_world.deploy import RealWorldPolicyRunner
from sensetwin.sensors.tactile.tactile_frame import TactileFrame


class _Arm:
    def read_state(self):
        return (
            np.zeros(7, dtype=np.float32),
            0.04,
            np.eye(4, dtype=np.float32),
        )


class _Tactile:
    def __init__(self) -> None:
        self.calls = 0

    def read_tactile_rgb(self) -> np.ndarray:
        self.calls += 1
        return np.full((12, 8, 3), self.calls, dtype=np.uint8)


def test_capture_wraps_each_real_tactile_image_once() -> None:
    left = _Tactile()
    right = _Tactile()
    runner = object.__new__(RealWorldPolicyRunner)
    runner.arm = _Arm()
    runner.cameras = {}
    runner.tactile_pads = {"pad_left": left, "pad_right": right}

    frame = runner.capture_observation()

    assert left.calls == right.calls == 1
    assert isinstance(frame.tactile["pad_left"], TactileFrame)
    assert isinstance(frame.tactile["pad_right"], TactileFrame)
    assert not hasattr(frame, "tactile_depth")
