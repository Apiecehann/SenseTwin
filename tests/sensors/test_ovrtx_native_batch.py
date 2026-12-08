"""OVRTX camera reads use IsaacLab's native multi-camera batch."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any


def test_ovrtx_pre_render_uses_native_sensor_batch(monkeypatch: Any) -> None:
    from isaaclab.sensors import SensorBase
    from sensetwin.sensors.vision.camera import pre_render_ovrtx_cameras

    class FakeRenderer:
        def __init__(self, renderer_type: str):
            self.cfg = SimpleNamespace(renderer_type=renderer_type)

    class FakeSensor:
        supports_batch_update = True

        def __init__(self, renderer_type: str):
            self._renderer = FakeRenderer(renderer_type)

    calls = []

    monkeypatch.setattr("sensetwin.sensors.vision.camera.level_camera", calls.append)

    def update_batch(sensors, dt):
        calls.append((list(sensors), dt))

    monkeypatch.setattr(SensorBase, "update_batch", update_batch)

    scene = FakeSensor("ovrtx")
    wrist = FakeSensor("ovrtx")
    other = FakeSensor("newton_warp")
    env = SimpleNamespace(
        scene={
            "camera_scene": scene,
            "camera_wrist": wrist,
            "camera_other": other,
        }
    )

    pre_render_ovrtx_cameras(env, ("scene", "wrist", "scene", "other"))

    assert calls == [scene, wrist, ([scene, wrist], 0.0)]
