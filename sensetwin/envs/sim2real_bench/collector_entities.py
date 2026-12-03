"""Entity motion and contact readings for Bench collection."""

from __future__ import annotations

from typing import Any

import numpy as np

CONTROL_HZ = 30


def force_peaks(env: Any) -> tuple[float, dict[str, float]]:
    """Returns peak pair force and per-pad forces for world zero."""
    contacts = env.contact_forces()
    pair = {
        name: float(values[0].item())
        for name, values in contacts["pair"].items()
    }
    pads = {
        name: float(values[0].item())
        for name, values in contacts["pad"].items()
    }
    return max(pair.values(), default=0.0), pads


def entity_positions(env: Any) -> dict[str, np.ndarray]:
    """Returns each entity's current world position."""
    positions = {}
    for name in env.scene.benchmark_entity_names:
        position = _entity_position(env, name)
        if position is not None:
            positions[name] = position
    return positions


def _entity_position(
    env: Any,
    name: str,
) -> np.ndarray | None:
    entity = env.scene[name]
    data = getattr(entity, "data", None)
    if data is None or not hasattr(data, "root_link_pose_w"):
        return None
    return (
        data.root_link_pose_w.torch[0, :3]
        .detach()
        .cpu()
        .numpy()
        .copy()
    )


def object_speed(
    env: Any,
    previous: dict[str, np.ndarray],
) -> float:
    """Returns peak entity speed for the current control interval."""
    speed = float(env.context(0).custom_speed)
    speed = _advance_speeds(env, previous, speed)
    return speed if speed > 0.012 else 0.0


def _advance_speeds(
    env: Any,
    previous: dict[str, np.ndarray],
    speed: float,
) -> float:
    for name, old in previous.items():
        current = _entity_position(env, name)
        if current is None:
            continue
        speed = max(
            speed,
            float(np.linalg.norm(current - old) * CONTROL_HZ),
        )
        previous[name] = current.copy()
    return speed


def activity(ctx: Any, force: float, speed: float) -> float:
    """Returns the scripted or physical activity score."""
    if ctx.custom_activity > 0.0:
        return float(ctx.custom_activity)
    if force > 0.25 and speed > 0.025:
        return float(min(1.0, speed / 0.15))
    return 0.0


def is_divergence(error: Exception) -> bool:
    text = str(error).lower()
    return "not finite" in text or "nan" in text
