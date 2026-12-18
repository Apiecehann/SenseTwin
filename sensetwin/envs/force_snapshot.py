"""One immutable rigid and soft-pad force read per environment step."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from sensetwin.sensors.tactile.tactile import tactile_entity_name


@dataclass(frozen=True, slots=True)
class ForceSnapshot:
    """Contact values shared by tactile, audio and dataset consumers."""

    jaws: np.ndarray
    total: np.ndarray


def invalidate_force_snapshot(env: Any) -> None:
    """Drops the snapshot before physics advances or a reset overwrites it."""
    if hasattr(env, "_sensed_force_snapshot"):
        delattr(env, "_sensed_force_snapshot")


def force_snapshot(env: Any) -> ForceSnapshot:
    """Returns the current step's read-only rigid and soft-pad forces."""
    key = _cache_key(env)
    cached = getattr(env, "_sensed_force_snapshot", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    snapshot = _read_snapshot(env)
    snapshot.jaws.setflags(write=False)
    snapshot.total.setflags(write=False)
    env._sensed_force_snapshot = (key, snapshot)
    return snapshot


def jaw_forces_6d(env: Any) -> np.ndarray:
    """Returns a caller-owned copy of unified world jaw forces `(E, 6)`."""
    return force_snapshot(env).jaws.copy()


def contact_force_per_env(env: Any) -> np.ndarray:
    """Returns the snapshot's total contact-force norm per environment."""
    return force_snapshot(env).total.copy()


def _cache_key(env: Any) -> tuple[int, tuple[int, ...]]:
    sim = getattr(env, "sim", None)
    step = 0 if sim is None else int(sim.get_physics_step_count())
    reset = getattr(env, "_force_reset_step", ())
    return step, tuple(int(value) for value in reset)


def _read_snapshot(env: Any) -> ForceSnapshot:
    rigid, names = _rigid_forces(env)
    jaws = _jaws_from_rigid(rigid, int(env.num_envs), names)
    soft = _soft_pad_forces_6d(env)
    jaws += soft
    total = _total_force(env, rigid, soft)
    return ForceSnapshot(
        jaws=jaws.astype(np.float32),
        total=np.asarray(total, dtype=np.float32),
    )


def _rigid_forces(env: Any) -> tuple[np.ndarray | None, list[Any]]:
    sensor = _contact_sensor(env)
    if sensor is None:
        return None, []
    return _read_rigid(sensor)


def _read_rigid(sensor: Any) -> tuple[np.ndarray | None, list[Any]]:
    try:
        values = sensor.data.net_forces_w
        if values is None:
            return None, []
        return _to_numpy(values), _sensor_names(sensor)
    except Exception:
        return None, []


def _contact_sensor(env: Any) -> Any:
    try:
        if "contact" not in env.scene.keys():
            return None
        return env.scene["contact"]
    except Exception:
        return None


def _sensor_names(sensor: Any) -> list[Any]:
    try:
        return list(
            getattr(sensor, "sensor_names", None)
            or getattr(sensor, "body_names", [])
            or []
        )
    except Exception:
        return []


def _total_force(
    env: Any,
    rigid: np.ndarray | None,
    soft: np.ndarray,
) -> np.ndarray:
    native = getattr(env, "contact_force_per_env", None)
    if callable(native):
        values = _to_numpy(native())
        return np.asarray(values, dtype=np.float32).reshape(int(env.num_envs))
    total = np.zeros((int(env.num_envs),), dtype=np.float32)
    total += _rigid_total(rigid)
    soft_norm = np.linalg.norm(soft[:, 0:3], axis=-1)
    soft_norm += np.linalg.norm(soft[:, 3:6], axis=-1)
    return total + soft_norm.astype(np.float32)


def _rigid_total(rigid: np.ndarray | None) -> np.ndarray:
    if rigid is None:
        return np.zeros(1, dtype=np.float32)
    try:
        return np.linalg.norm(rigid, axis=-1).sum(axis=-1).astype(np.float32)
    except Exception:
        return np.zeros(1, dtype=np.float32)


def _jaws_from_rigid(
    rigid: np.ndarray | None,
    num_envs: int,
    names: list[Any],
) -> np.ndarray:
    out = np.zeros((num_envs, 6), dtype=np.float32)
    if rigid is None or rigid.ndim != 3 or rigid.shape[1] == 0:
        return out
    if len(names) == rigid.shape[1]:
        return _named_jaws(rigid, names, out)
    return _positional_jaws(rigid, out)


def _named_jaws(
    rigid: np.ndarray,
    names: list[Any],
    out: np.ndarray,
) -> np.ndarray:
    left = [i for i, name in enumerate(names) if "left" in str(name).lower()]
    right = [i for i, name in enumerate(names) if "right" in str(name).lower()]
    if not (left or right):
        return _positional_jaws(rigid, out)
    return _store_named_jaws(rigid, out, left, right)


def _store_named_jaws(
    rigid: np.ndarray,
    out: np.ndarray,
    left: list[int],
    right: list[int],
) -> np.ndarray:
    if left:
        out[:, 0:3] = rigid[:, left, :].sum(axis=1)
    if right:
        out[:, 3:6] = rigid[:, right, :].sum(axis=1)
    return out


def _positional_jaws(rigid: np.ndarray, out: np.ndarray) -> np.ndarray:
    count = rigid.shape[1]
    if count >= 4:
        half = count // 2
        out[:, 0:3] = rigid[:, :half, :].sum(axis=1)
        out[:, 3:6] = rigid[:, half:, :].sum(axis=1)
    elif count >= 2:
        out[:, 0:3] = rigid[:, 0, :]
        out[:, 3:6] = rigid[:, -1, :]
    else:
        out[:, 0:3] = rigid[:, 0, :]
    return out


def _soft_pad_forces_6d(env: Any) -> np.ndarray:
    num_envs = int(env.num_envs)
    out = np.zeros((num_envs, 6), dtype=np.float32)
    try:
        for name in getattr(env.cfg.sensors, "tactile_observe", ()):
            _accumulate_pad_force(out, env, name, num_envs)
    except Exception:
        pass
    return out


def _accumulate_pad_force(
    out: np.ndarray,
    env: Any,
    name: str,
    num_envs: int,
) -> None:
    values = _one_pad_force(env, name, num_envs)
    if values is None:
        return
    side = 3 if "right" in str(name).lower() else 0
    out[:, side:side + 3] += values


def _one_pad_force(
    env: Any,
    name: str,
    num_envs: int,
) -> np.ndarray | None:
    entity = tactile_entity_name(name)
    if entity not in env.scene.keys():
        return None
    sensor = env.scene[entity]
    if not hasattr(sensor, "contact_force_w"):
        return None
    return np.asarray(
        sensor.contact_force_w(), dtype=np.float32
    ).reshape(num_envs, 3)


def _to_numpy(values: Any) -> np.ndarray:
    if hasattr(values, "torch"):
        return values.torch.detach().cpu().numpy()
    if hasattr(values, "detach"):
        return values.detach().cpu().numpy()
    return _array_numpy(values)


def _array_numpy(values: Any) -> np.ndarray:
    if hasattr(values, "warp") and hasattr(values.warp, "numpy"):
        return np.asarray(values.warp.numpy())
    if hasattr(values, "numpy"):
        return np.asarray(values.numpy())
    return np.asarray(values)
