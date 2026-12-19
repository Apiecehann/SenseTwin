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


CONTACT_FIELDS = (
    "rigid_contact_shape0", "rigid_contact_shape1",
    "rigid_contact_point0", "rigid_contact_point1",
    "rigid_contact_normal", "force",
)


def contact_arrays(manager: Any, strict=False) -> dict | None:
    try:
        return _reader(strict)(manager.get_contacts())
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        if strict:
            raise RuntimeError(f"Bench contact evidence: {exc}") from exc
        return None


def _reader(strict):
    return _read_contacts if strict else _optional_contacts


def _optional_contacts(contacts):
    count = array_values(contacts.rigid_contact_count)
    if count is None or not count.size:
        return None
    arrays = _buffers(contacts)
    size = min(max(0, int(count.flat[0])), len(arrays["force"]))
    return dict(arrays, count=size)


def _read_contacts(contacts):
    count = array_values(contacts.rigid_contact_count)
    if count is None or count.size != 1:
        raise ValueError("missing contact count")
    size = count.item()
    if not (np.isfinite(size) and size.is_integer() and size >= 0):
        raise ValueError("invalid contact count")
    return _active_contacts(contacts, int(size))


def _active_contacts(contacts, size):
    if not size:
        return {"count": 0}
    arrays = _buffers(contacts)
    if len(arrays["force"]) < size:
        raise ValueError("contact count exceeds buffer capacity")
    _validate_finite(arrays, size)
    return dict(arrays, count=size)


def _buffers(contacts):
    arrays = {name: array_values(getattr(contacts, name))
              for name in CONTACT_FIELDS}
    if any(value is None for value in arrays.values()):
        raise ValueError("missing contact geometry or force")
    if not _valid_contact_shapes(arrays):
        raise ValueError("invalid contact geometry or force layout")
    return arrays


def _validate_finite(arrays, size):
    if not all(np.isfinite(v[:size]).all() for v in arrays.values()):
        raise ValueError("nonfinite contact geometry or force")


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
