"""Entity motion and canonical contact readings for Bench audio."""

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


def activity(ctx: Any, force: float, speed: float, slip: float = 0.0) -> float:
    """Returns measured activity, allowing scripted amplification."""
    del force, speed
    measured = float(slip)
    if measured <= 0.0:
        return 0.0
    return min(1.0, max(0.0, measured, float(ctx.custom_activity)))


def is_divergence(error: Exception) -> bool:
    text = str(error).lower()
    return "not finite" in text or "nan" in text


def contact_pair_specs(pairs, labels: tuple[str, ...]) -> dict:
    specs = {}
    for name, first, second in pairs:
        first_shapes = {index for index, label in enumerate(labels)
                        if any(word in label for word in first)}
        second_shapes = {index for index, label in enumerate(labels)
                         if any(word in label for word in second)}
        specs[str(name)] = (first_shapes, second_shapes)
    return specs


def array_values(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    return np.asarray(getattr(value, "numpy", lambda: value)(),
                      dtype=np.float64).copy()


def index_values(value: Any) -> np.ndarray:
    array = array_values(value)
    if array is None:
        return np.empty(0, dtype=np.int64)
    return array.astype(np.int64)


def valid_body_state(poses: Any, twists: Any) -> tuple | None:
    if poses is None or twists is None:
        return None
    if not _valid_body_shapes(poses, twists):
        return None
    return poses, twists


def _valid_body_shapes(poses: np.ndarray, twists: np.ndarray) -> bool:
    valid = poses.ndim == 2 and poses.shape[1] == 7
    return valid and twists.shape == (poses.shape[0], 6)


def contact_arrays(manager: Any) -> dict | None:
    try:
        contacts = manager.get_contacts()
        arrays = {
            name: array_values(getattr(contacts, name, None))
            for name in (
                "rigid_contact_shape0", "rigid_contact_shape1",
                "rigid_contact_point0", "rigid_contact_point1",
                "rigid_contact_normal", "force",
            )
        }
        count = array_values(contacts.rigid_contact_count)
        if not _ready_contacts(count, arrays):
            return None
        arrays["count"] = min(
            max(0, int(count.reshape(-1)[0])),
            len(arrays["rigid_contact_shape0"]),
        )
        return arrays
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return None


def _ready_contacts(count, arrays) -> bool:
    if not _valid_count(count):
        return False
    if any(value is None for value in arrays.values()):
        return False
    return _valid_contact_shapes(arrays)


def _valid_count(count) -> bool:
    return count is not None and count.size > 0


def _valid_contact_shapes(arrays: dict) -> bool:
    shapes = [value.shape for value in arrays.values()]
    if not _valid_contact_dimensions(shapes):
        return False
    return _valid_contact_widths(shapes)


def _valid_contact_dimensions(shapes: list) -> bool:
    if any(len(shape) != 1 for shape in shapes[:2]):
        return False
    if any(len(shape) != 2 for shape in shapes[2:]):
        return False
    return len({shape[0] for shape in shapes}) == 1


def _valid_contact_widths(shapes: list) -> bool:
    widths = (3, 3, 3, 6)
    return all(shape[1] == width
               for shape, width in zip(shapes[2:], widths))


def contact_world_rows(
    world: int, contacts: dict, shape_world: np.ndarray,
) -> list:
    indices = np.flatnonzero(shape_world == world)
    count = contacts["count"]
    return [index for index in range(count)
            if int(contacts["rigid_contact_shape0"][index]) in indices
            or int(contacts["rigid_contact_shape1"][index]) in indices]
