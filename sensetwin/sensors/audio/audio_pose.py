"""Validate microphone placements and resolve their world poses.

A microphone placement is a scene-relative prim path plus a local transform.
World placements are static; scene placements follow the built asset's root or
body link. All public poses are ``(E, 7)`` float32 rows of position and an
``xyzw`` quaternion.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from sensetwin.sensors.audio.audio_pose_math import (
    AudioPoseError,
    as_numpy,
    compose_audio_poses,
    finite_vector,
    validate_pose_array,
    validate_world_poses,
)

__all__ = [
    "AudioPoseError",
    "compose_audio_poses",
    "resolve_audio_poses",
    "validate_audio_pose",
    "validate_world_poses",
]

_TOLERANCE = 1.0e-6


@dataclass(frozen=True)
class _Asset:
    name: str
    asset: Any
    cfg: Any
    body: str


def validate_audio_pose(
    bind: str = "",
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
) -> tuple[str, tuple[float, ...], tuple[float, ...]]:
    """Return a canonical bind and validated local position/quaternion."""
    if not isinstance(bind, str):
        raise AudioPoseError("An audio bind must be a string")
    text = bind.strip()
    if text.startswith("/"):
        raise AudioPoseError("An audio bind must be scene-relative")
    text = text.strip("/")
    if not text or text.lower() == "world":
        canonical = "world"
    else:
        parts = text.split("/")
        if any(part in ("", ".", "..") for part in parts):
            raise AudioPoseError(f"Invalid scene-relative audio bind {bind!r}")
        canonical = "/".join(parts)
    position = finite_vector(pos, 3, "microphone pos")
    quaternion = finite_vector(rot, 4, "microphone rot")
    norm = float(np.linalg.norm(quaternion))
    if abs(norm - 1.0) > _TOLERANCE:
        raise AudioPoseError("A microphone rot quaternion must have unit norm")
    return canonical, tuple(position.tolist()), tuple(quaternion / norm)


def resolve_audio_poses(
    env: Any,
    *,
    bind: str = "",
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
    num_envs: int | None = None,
) -> np.ndarray:
    """Resolve a placement to one world pose per environment."""
    canonical, position, quaternion = validate_audio_pose(bind, pos, rot)
    count = _num_envs(env) if num_envs is None else int(num_envs)
    if count <= 0:
        raise AudioPoseError("An audio pose needs at least one environment")
    local = np.tile(
        np.array((*position, *quaternion), dtype=np.float32), (count, 1)
    )
    if canonical == "world":
        return local
    ref = _resolve_asset(env, canonical)
    parent = _bound_pose(env, ref, count)
    return compose_audio_poses(parent, local)


def _num_envs(env: Any) -> int:
    value = getattr(env, "num_envs", None)
    if value is None:
        scene = getattr(env, "scene", None)
        value = getattr(getattr(scene, "cfg", None), "num_envs", None)
    if value is None:
        raise AudioPoseError("Cannot resolve an audio pose without num_envs")
    return int(value)


def _scene_configs(env: Any) -> tuple[Any, ...]:
    candidates = (
        getattr(getattr(env, "scene", None), "cfg", None),
        getattr(getattr(env, "cfg", None), "scene", None),
    )
    result = []
    for item in candidates:
        if item is not None and all(item is held for held in result):
            result.append(item)
    return tuple(result)


def _resolve_asset(env: Any, bind: str) -> _Asset:
    parts = bind.split("/")
    for scene_cfg in _scene_configs(env):
        for name, cfg in vars(scene_cfg).items():
            if _config_matches(cfg, parts):
                body = parts[-1] if len(parts) > 1 else ""
                return _Asset(name, _built_asset(env, name), cfg, body)
    for name in _built_names(env):
        asset = _built_asset(env, name)
        cfg = getattr(asset, "cfg", None)
        if _config_matches(cfg, parts):
            body = parts[-1] if len(parts) > 1 else ""
            return _Asset(name, asset, cfg, body)
    raise AudioPoseError(f"Audio bind {bind!r} names no scene asset")


def _config_matches(cfg: Any, parts: list[str]) -> bool:
    path = getattr(cfg, "prim_path", None)
    if not isinstance(path, str):
        return False
    segments = path.replace("\\", "/").strip("/").split("/")
    if len(parts) > 1 and segments[-1] == parts[0]:
        return True
    return tuple(segments[-len(parts):]) == tuple(parts)


def _built_names(env: Any) -> tuple[str, ...]:
    scene = getattr(env, "scene", None)
    keys = getattr(scene, "keys", None)
    if callable(keys):
        return tuple(str(key) for key in keys())
    return ()


def _built_asset(env: Any, name: str) -> Any:
    scene = getattr(env, "scene", None)
    try:
        return scene[name]
    except (KeyError, TypeError, IndexError) as error:
        raise AudioPoseError(
            f"Audio bind asset {name!r} is not built"
        ) from error


def _bound_pose(env: Any, ref: _Asset, count: int) -> np.ndarray:
    pose = _body_pose(ref) if ref.body else None
    if pose is None:
        pose = _root_pose(env, ref)
    if pose is None:
        raise AudioPoseError(f"Audio bind {ref.body!r} has no runtime pose")
    pose = validate_pose_array(pose)
    if len(pose) == 1 and count > 1:
        pose = np.repeat(pose, count, axis=0)
    if len(pose) != count:
        raise AudioPoseError("Audio bound pose does not match num_envs")
    return pose


def _body_pose(ref: _Asset) -> np.ndarray | None:
    data = getattr(ref.asset, "data", None)
    if data is None:
        raise AudioPoseError(f"Audio body {ref.body!r} has no runtime data")
    poses = getattr(data, "body_link_pose_w", None)
    if poses is None:
        return None
    index = _body_index(ref)
    rows = as_numpy(poses)
    if rows.ndim != 3 or rows.shape[0] < 1:
        raise AudioPoseError("Audio body poses must have shape (E, B, 7)")
    if index >= rows.shape[1]:
        raise AudioPoseError("Audio body pose is outside the body buffer")
    return rows[:, index, :]


def _body_index(ref: _Asset) -> int:
    for owner in (ref.asset, getattr(ref.asset, "data", None)):
        names = getattr(owner, "body_names", None)
        if names is not None:
            names = [str(name) for name in names]
            if ref.body in names:
                return names.index(ref.body)
            raise AudioPoseError(
                f"Audio bind body {ref.body!r} is absent; bodies are {names}"
            )
    finder = getattr(ref.asset, "find_bodies", None)
    if callable(finder):
        rows, names = finder([ref.body], preserve_order=True)
        if len(rows):
            return int(rows[0])
    raise AudioPoseError(f"Audio body {ref.body!r} cannot be resolved")


def _root_pose(env: Any, ref: _Asset) -> np.ndarray | None:
    data = getattr(ref.asset, "data", None)
    poses = getattr(data, "root_link_pose_w", None)
    if poses is not None:
        return as_numpy(poses)
    position = getattr(data, "root_pos_w", None)
    quaternion = getattr(data, "root_quat_w", None)
    if position is not None and quaternion is not None:
        quaternion = as_numpy(quaternion)
        return np.concatenate(
            (as_numpy(position), quaternion[..., [1, 2, 3, 0]]), axis=-1
        )
    return _configured_root_pose(env, ref)


def _configured_root_pose(env: Any, ref: _Asset) -> np.ndarray:
    state = getattr(ref.cfg, "init_state", None)
    position = getattr(state, "pos", (0.0, 0.0, 0.0))
    quaternion = getattr(state, "rot", (0.0, 0.0, 0.0, 1.0))
    quaternion = np.asarray(quaternion, dtype=np.float64)[[1, 2, 3, 0]]
    local = np.array((*position, *quaternion), dtype=np.float64)
    local = validate_pose_array(local[None, :])[0]
    scene = getattr(env, "scene", None)
    origins = getattr(scene, "env_origins", None)
    if origins is None:
        return local[None, :]
    origin = as_numpy(origins)
    if origin.ndim == 1:
        origin = origin[None, :]
    if origin.ndim != 2 or origin.shape[1] != 3:
        raise AudioPoseError("Scene env_origins must have shape (E, 3)")
    parent = np.concatenate(
        (origin, np.tile((0.0, 0.0, 0.0, 1.0), (len(origin), 1))), axis=1
    )
    return compose_audio_poses(
        parent, np.repeat(local[None, :], len(origin), axis=0)
    )


