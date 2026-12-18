"""Acquisition, cache and depth-profile state behind camera snapshots."""

from __future__ import annotations

from typing import Any

import numpy as np

from sensetwin.sensors.vision.camera import frames_from_sensor
from sensetwin.sensors.vision.camera_depth_profile import profiled_depth
from sensetwin.sensors.vision.lens import LensModel

_CACHE = "_osl_camera_sample"


def numpy_value(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy().copy()
    return _numpy_array(value)


def _numpy_array(value: Any) -> np.ndarray:
    if hasattr(value, "torch"):
        return value.torch.detach().cpu().numpy().copy()
    if hasattr(value, "numpy"):
        return value.numpy().copy()
    return np.asarray(value).copy()


def sample_state(
    sensor: Any,
    lens: LensModel,
    decision_time: float,
    *,
    allow_bvh_depth: bool,
    step_id: int | None,
    depth_profile: str,
    view_name: str,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]:
    _validate_decision_time(decision_time)
    rgb, depth, frames, last, acquired, pose = _acquisition(
        sensor,
        decision_time,
    )
    prof_norm = str(depth_profile or "").strip().lower()
    cache = getattr(sensor, _CACHE, None)
    need_init = _needs_init(cache, rgb)
    fresh = _fresh_frames(cache, frames, last, prof_norm, need_init)
    depth = _resolve_depth(
        sensor, lens, pose, depth, cache, fresh, need_init,
        allow_bvh_depth, step_id,
    )
    cache = _prepare_cache(
        sensor, cache, rgb, depth, frames, last, pose, acquired,
        prof_norm, need_init,
    )
    _check_depth_availability(cache, depth)
    _update_base_cache(cache, fresh, frames, last, rgb, pose, acquired)
    depth = _update_depth_cache(
        cache, depth, fresh, frames, rgb, lens, prof_norm, view_name,
    )
    return _snapshot(cache, depth, decision_time)


def _validate_decision_time(decision_time: float) -> None:
    if not np.isfinite(decision_time) or decision_time < 0:
        raise ValueError(
            "decision time must be finite nonnegative simulation seconds"
        )


def _acquisition(
    sensor: Any,
    decision_time: float,
) -> tuple[
    np.ndarray,
    np.ndarray | None,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    rgb, depth = frames_from_sensor(sensor)
    data = sensor.data
    frames = numpy_value(sensor.frame).reshape(-1)
    last = numpy_value(sensor._timestamp_last_update).reshape(-1).astype(float)
    now = numpy_value(sensor._timestamp).reshape(-1).astype(float)
    age = now - last
    if np.any(age < -1e-5):
        raise ValueError(
            "camera acquisition is later than its simulation clock"
        )
    acquired = decision_time - np.maximum(age, 0)
    pose = np.concatenate(
        (numpy_value(data.pos_w), numpy_value(data.quat_w_opengl)),
        axis=-1,
    )
    if not np.isfinite(pose).all():
        raise ValueError("camera returned a non-finite acquisition pose")
    return rgb, depth, frames, last, acquired, pose


def _needs_init(cache: Any, rgb: np.ndarray) -> bool:
    return cache is None or cache["rgb"].shape != rgb.shape


def _fresh_frames(
    cache: Any,
    frames: np.ndarray,
    last: np.ndarray,
    prof_norm: str,
    need_init: bool,
) -> np.ndarray:
    if need_init:
        return np.ones_like(frames, dtype=bool)
    if cache.get("depth_profile", "") != prof_norm:
        return np.ones_like(frames, dtype=bool)
    return (frames != cache["frames"]) | (last != cache["last"])


def _resolve_depth(
    sensor: Any,
    lens: LensModel,
    pose: np.ndarray,
    depth: np.ndarray | None,
    cache: Any,
    fresh: np.ndarray,
    need_init: bool,
    allow_bvh_depth: bool,
    step_id: int | None,
) -> np.ndarray | None:
    if depth is not None:
        return depth
    if not allow_bvh_depth:
        return None
    return _missing_depth(
        sensor, lens, pose, cache, fresh, need_init, step_id,
    )


def _missing_depth(
    sensor: Any,
    lens: LensModel,
    pose: np.ndarray,
    cache: Any,
    fresh: np.ndarray,
    need_init: bool,
    step_id: int | None,
) -> np.ndarray:
    if any((need_init, np.any(fresh))):
        return _cast_depth(sensor, lens, pose, step_id)
    if cache is None or cache["depth"] is None:
        raise RuntimeError("allowed BVH depth has no cached measurement")
    return cache["depth"]


def _cast_depth(
    sensor: Any,
    lens: LensModel,
    pose: np.ndarray,
    step_id: int | None,
) -> np.ndarray:
    from sensetwin.sensors.vision.bvh_depth import cast_bvh_depth

    near_m, far_m = _clip_range(sensor)
    depth = cast_bvh_depth(
        lens, pose, near_m=near_m, far_m=far_m, step_id=step_id,
    )
    if depth is None:
        raise RuntimeError("allowed BVH depth cast returned no measurement")
    return depth


def _clip_range(sensor: Any) -> tuple[float, float]:
    spawn = getattr(getattr(sensor, "cfg", None), "spawn", None)
    clip = getattr(spawn, "clipping_range", (0.05, 5.0))
    near_m = float(clip[0]) if clip else 0.05
    far_m = min(float(clip[1]), 10.0) if clip else 5.0
    return near_m, far_m


def _prepare_cache(
    sensor: Any,
    cache: Any,
    rgb: np.ndarray,
    depth: np.ndarray | None,
    frames: np.ndarray,
    last: np.ndarray,
    pose: np.ndarray,
    acquired: np.ndarray,
    prof_norm: str,
    need_init: bool,
) -> dict[str, Any]:
    if need_init:
        cache = {
            "frames": np.full_like(frames, -1),
            "last": np.full_like(last, -1),
            "rgb": np.empty_like(rgb),
            "depth": None if depth is None else np.empty_like(depth),
            "pose": np.empty_like(pose),
            "acquired": np.empty_like(acquired),
            "depth_profile": prof_norm,
        }
        setattr(sensor, _CACHE, cache)
    return cache


def _check_depth_availability(cache: Any, depth: np.ndarray | None) -> None:
    if (depth is None) != (cache["depth"] is None):
        raise ValueError(
            "camera depth availability changed within one recording"
        )


def _update_base_cache(
    cache: Any,
    fresh: np.ndarray,
    frames: np.ndarray,
    last: np.ndarray,
    rgb: np.ndarray,
    pose: np.ndarray,
    acquired: np.ndarray,
) -> None:
    values = (
        ("frames", frames),
        ("last", last),
        ("rgb", rgb),
        ("pose", pose),
        ("acquired", acquired),
    )
    for name, value in values:
        cache[name][fresh] = value[fresh]


def _update_depth_cache(
    cache: Any,
    depth: np.ndarray | None,
    fresh: np.ndarray,
    frames: np.ndarray,
    rgb: np.ndarray,
    lens: LensModel,
    prof_norm: str,
    view_name: str,
) -> np.ndarray | None:
    if depth is None:
        return None
    if np.any(fresh):
        depth = profiled_depth(
            depth, fresh, frames, rgb, lens, prof_norm, view_name,
        )
    cache["depth"][fresh] = depth[fresh]
    cache["depth_profile"] = prof_norm
    return depth


def _snapshot(
    cache: Any,
    depth: np.ndarray | None,
    decision_time: float,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]:
    acquired = cache["acquired"]
    # Sensor float32 clocks can round across a control boundary.
    if np.any(acquired > decision_time + 1e-5):
        raise ValueError(
            "cached frame lies after the decision; reset its camera snapshot"
        )
    timing = np.column_stack((
        acquired,
        acquired,
        np.full_like(acquired, decision_time),
        np.ones_like(acquired),
    ))
    cached_depth = None if depth is None else cache["depth"].copy()
    return cache["rgb"].copy(), cached_depth, cache["pose"].copy(), timing
