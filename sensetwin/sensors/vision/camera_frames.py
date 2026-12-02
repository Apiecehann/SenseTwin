"""Resolve and draw named camera views for a live environment."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from sensetwin.sensors.vision.camera import (
    camera_entity_name,
    frames_from_sensor,
)


class CameraFrameError(RuntimeError):
    """Raised when a requested camera is absent from the built scene."""


def camera_sensors(
    env: Any,
    views: Sequence[str],
) -> dict[str, Any]:
    """Returns each view's sensor, refusing a missing built camera."""
    found: dict[str, Any] = {}
    for view in views:
        name = camera_entity_name(view)
        if name not in env.scene.keys():
            available = sorted(
                key
                for key in env.scene.keys()
                if key.startswith("camera_")
            )
            raise CameraFrameError(
                f"camera {view!r} is not built in this scene, so its "
                f"frames cannot be drawn again; the scene carries "
                f"{available}"
            )
        found[view] = env.scene[name]
    return found


def draw_frames(
    env: Any,
    sensors: Mapping[str, Any],
    data_types: Mapping[str, tuple[str, ...]],
    *,
    env_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Advances each camera clock and returns selected current frames."""
    env.scene.sim.render_context.reset_transform_cadence()
    drawn: dict[str, Any] = {}
    for view, sensor in sensors.items():
        sensor.update(float(sensor.cfg.update_period))
        rgb, depth = frames_from_sensor(sensor, env_ids=env_ids)
        drawn[view] = (
            (rgb, depth)
            if "depth" in tuple(data_types[view])
            else rgb
        )
    return drawn
