"""Acquisition-time camera snapshots; clocks and poses belong to frames."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
import zlib

import numpy as np

from sensetwin.sensors.vision.camera import (
    _resolve_env_ids,
    frames_from_sensor,
)
from sensetwin.sensors.vision.lens import LensModel
from sensetwin.sensors.geometry.pointcloud import depth_to_pointcloud, pointcloud_input

_CACHE = "_osl_camera_sample"


@dataclass(frozen=True)
class CameraSample:
    rgb: np.ndarray
    depth: np.ndarray | None
    pose: np.ndarray
    timing: np.ndarray  # acquisition, available, decision, valid; (E, 4)
    lens: LensModel

    def values(
        self,
        modality: str,
        *,
        env_ids: Sequence[int] | None = None,
    ) -> np.ndarray:
        selected = _resolve_env_ids(env_ids, int(self.rgb.shape[0]))
        if modality == "rgb":
            return self.rgb[selected].copy()
        if self.depth is None:
            raise ValueError(f"required {modality} input has no depth measurement")
        depth = self.depth[selected]
        points, valid = depth_to_pointcloud(depth, self.lens)
        if modality == "depth":
            return np.stack(
                (np.where(valid, depth, 0), valid),
                axis=-1,
            ).astype(np.float32)
        if modality == "pointcloud":
            return pointcloud_input(points, valid)
        raise ValueError(f"unsupported camera modality {modality!r}")


def _numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy().copy()
    if hasattr(value, "torch"):
        return value.torch.detach().cpu().numpy().copy()
    if hasattr(value, "numpy"):
        return value.numpy().copy()
    return np.asarray(value).copy()


def sample_camera(
    sensor: Any,
    lens: LensModel,
    decision_time: float,
    *,
    allow_bvh_depth: bool = True,
    step_id: int | None = None,
    depth_profile: str = "",
    view_name: str = "",
) -> CameraSample:
    """Return causal, owned samples without relabelling a reused frame.

    When a photorealistic USD renderer (e.g. ``ovrtx``) produces RGB without a native depth AOV,
    casts calibrated metric ray-distance depth via Newton 1.6's GPU shape BVH when ``allow_bvh_depth``
    is enabled, preserving pixel-exact RGB-D alignment on Lab-Real2Sim scenes.
    """
    if not np.isfinite(decision_time) or decision_time < 0:
        raise ValueError("decision time must be finite nonnegative simulation seconds")
    rgb, depth = frames_from_sensor(sensor)
    data = sensor.data
    frames = _numpy(sensor.frame).reshape(-1)
    last = _numpy(sensor._timestamp_last_update).reshape(-1).astype(float)
    now = _numpy(sensor._timestamp).reshape(-1).astype(float)
    age = now - last
    if np.any(age < -1e-5):
        raise ValueError("camera acquisition is later than its simulation clock")
    acquired = decision_time - np.maximum(age, 0)
    pose = np.concatenate((_numpy(data.pos_w), _numpy(data.quat_w_opengl)), axis=-1)
    if not np.isfinite(pose).all():
        raise ValueError("camera returned a non-finite acquisition pose")
    prof_norm = str(depth_profile or "").strip().lower()
    cache = getattr(sensor, _CACHE, None)
    need_init = cache is None or cache["rgb"].shape != rgb.shape
    if need_init:
        fresh = np.ones_like(frames, dtype=bool)
    else:
        prof_changed = cache.get("depth_profile", "") != prof_norm
        fresh = (
            np.ones_like(frames, dtype=bool)
            if prof_changed
            else ((frames != cache["frames"]) | (last != cache["last"]))
        )
    if depth is None and allow_bvh_depth:
        if need_init or np.any(fresh):
            try:
                from sensetwin.sensors.vision.bvh_depth import cast_bvh_depth
                clip = getattr(getattr(getattr(sensor, "cfg", None), "spawn", None), "clipping_range", (0.05, 5.0))
                near_m = float(clip[0]) if clip else 0.05
                far_m = min(float(clip[1]), 10.0) if clip else 5.0
                depth = cast_bvh_depth(lens, pose, near_m=near_m, far_m=far_m, step_id=step_id)
            except Exception:
                depth = None
        elif cache is not None and cache["depth"] is not None:
            depth = cache["depth"]
    if need_init:
        cache = {"frames": np.full_like(frames, -1), "last": np.full_like(last, -1),
                 "rgb": np.empty_like(rgb), "depth": None if depth is None else np.empty_like(depth),
                 "pose": np.empty_like(pose), "acquired": np.empty_like(acquired),
                 "depth_profile": prof_norm}
        setattr(sensor, _CACHE, cache)
    if (depth is None) != (cache["depth"] is None):
        raise ValueError("camera depth availability changed within one recording")
    for name, value in (("frames", frames), ("last", last), ("rgb", rgb),
                        ("pose", pose), ("acquired", acquired)):
        cache[name][fresh] = value[fresh]
    if depth is not None:
        if np.any(fresh):
            if prof_norm not in ("", "clean", "gt", "ideal", "none"):
                from sensetwin.sensors.vision.realsense_depth import apply_realsense_depth_model, resolve_depth_profile

                resolved_prof = resolve_depth_profile(prof_norm, view_name=view_name)
                if resolved_prof:
                    view_crc = zlib.crc32(str(view_name).encode("utf-8")) & 0xFFFFFFFF
                    depth_mod = depth.copy()
                    for e_idx in np.flatnonzero(fresh):
                        seed_e = ((int(frames[e_idx]) * 1000003) ^ (int(e_idx) * 9176) ^ view_crc) & 0xFFFFFFFF
                        depth_mod[e_idx] = apply_realsense_depth_model(
                            depth[e_idx], lens, profile=resolved_prof, rgb=rgb[e_idx], seed=seed_e
                        )
                    depth = depth_mod
            cache["depth"][fresh] = depth[fresh]
        cache["depth_profile"] = prof_norm
    acquired = cache["acquired"]
    # Sensor float32 clocks can round a few microseconds across a control boundary.
    if np.any(acquired > decision_time + 1e-5):
        raise ValueError("cached frame lies after the decision; reset its camera snapshot")
    timing = np.column_stack((acquired, acquired, np.full_like(acquired, decision_time),
                              np.ones_like(acquired)))
    return CameraSample(cache["rgb"].copy(), None if depth is None else cache["depth"].copy(),
                        cache["pose"].copy(), timing, lens)


def reset_camera_sample(sensor: Any, env_ids: Any = None) -> None:
    cache = getattr(sensor, _CACHE, None)
    if cache is None:
        return
    if env_ids is None:
        delattr(sensor, _CACHE)
    else:
        ids = _numpy(env_ids).astype(int).reshape(-1)
        cache["frames"][ids] = -1
