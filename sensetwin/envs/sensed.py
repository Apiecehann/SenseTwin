"""Read declared camera, tactile and audio observations."""
from __future__ import annotations

from typing import Any

import numpy as np

from sensetwin.envs.audio_sensed import audio_source_sensed
from sensetwin.envs.audio_source import select_speed_per_env
from sensetwin.sensors.vision.camera import (
    camera_entity_name, pre_render_ovrtx_cameras,
)
from sensetwin.sensors.vision.camera_sample import sample_camera
from .sensed_geometry import (
    capture_multiview_3d, policy_depth_views, simulation_time,
)
from sensetwin.sensors.tactile.tactile import tactile_entity_name
from sensetwin.envs.force_snapshot import (
    contact_force_per_env as _contact_force_per_env,
    _to_numpy,
    force_snapshot,
    jaw_forces_6d,
)
from sensetwin.envs.sensed_specs import (
    CAMERA_MODALITIES,
    FRAME_MODALITIES,
    SENSED_STORAGES,
    sensed_specs,
)


def _contact_force_for_pad(env, pad_name: str) -> np.ndarray:
    """Read a jaw force norm in newtons."""
    f6 = force_snapshot(env).jaws
    side = pad_name.lower()
    if "left" in side:
        return np.linalg.norm(f6[:, 0:3], axis=-1).astype(np.float32)
    if "right" in side:
        return np.linalg.norm(f6[:, 3:6], axis=-1).astype(np.float32)
    total = np.linalg.norm(f6[:, :3], axis=-1)
    return (total + np.linalg.norm(f6[:, 3:6], axis=-1)).astype(np.float32)


def _ee_speed_per_env(env) -> np.ndarray:
    """Read peak robot speed with lane-local position fallback."""
    data = _audio_robot_data(env)
    velocity = _robot_velocity(data)
    speed = None
    if velocity is not None:
        speed = _velocity_speed(velocity, int(env.num_envs))
    position = _position_speed(env, data, zero_without_pose=speed is not None)
    return select_speed_per_env(speed, position)


def _audio_robot_data(env) -> Any:
    if "robot" not in env.scene.keys():
        raise RuntimeError(
            "declared audio source requires robot speed data, "
            "but scene entity 'robot' is absent"
        )
    try:
        return env.scene["robot"].data
    except Exception as exc:
        raise RuntimeError(
            "failed to read robot data for declared audio speed"
        ) from exc


def _robot_velocity(rdata: Any) -> Any:
    vel = getattr(rdata, "body_link_lin_vel_w", None)
    if vel is not None:
        return vel
    vel = getattr(rdata, "body_com_lin_vel_w", None)
    return vel if vel is not None else getattr(rdata, "body_lin_vel_w", None)


def _velocity_speed(values: Any, num_envs: int) -> np.ndarray:
    array = _sensed_array(values, "audio robot linear velocity")
    _check_vector_source_shape(array, "audio robot linear velocity", num_envs)
    return np.linalg.norm(array, axis=-1).max(axis=-1).astype(np.float32)


def _position_speed(
    env,
    rdata: Any,
    *,
    zero_without_pose: bool,
) -> np.ndarray:
    num_envs = int(env.num_envs)
    pos_raw = getattr(rdata, "body_link_pos_w", None)
    if pos_raw is None:
        return _missing_pose_speed(num_envs, zero_without_pose)
    pos = _sensed_array(pos_raw, "audio robot body_link_pos_w")
    _check_vector_source_shape(pos, "audio robot body_link_pos_w", num_envs)
    pos = pos.astype(np.float32)
    return _pose_speed(env, pos)


def _missing_pose_speed(num_envs: int, zero_without_pose: bool) -> np.ndarray:
    if zero_without_pose:
        return np.zeros((num_envs,), dtype=np.float32)
    raise RuntimeError(
        "declared audio source requires robot speed data, "
        "but neither linear velocity nor body_link_pos_w is available"
    )


def _pose_speed(env, pos: np.ndarray) -> np.ndarray:
    num_envs = int(env.num_envs)
    now = simulation_time(env)
    prev = getattr(env, "_sensed_prev_robot_pos", None)
    prev_t = float(getattr(env, "_sensed_prev_robot_t", -1.0))
    env._sensed_prev_robot_pos = pos.copy()
    env._sensed_prev_robot_t = float(now)
    if prev is None:
        return np.zeros((num_envs,), dtype=np.float32)
    _check_cached_pose_shape(prev, pos)
    dt = float(now) - prev_t
    if not 1e-5 < dt < 1.0:
        return np.zeros((num_envs,), dtype=np.float32)
    disp = np.linalg.norm(pos - prev, axis=-1).max(axis=-1)
    return (disp / dt).astype(np.float32)


def _check_cached_pose_shape(prev: np.ndarray, pos: np.ndarray) -> None:
    if prev.shape != pos.shape:
        raise ValueError(
            "cached audio robot pose shape does not match current pose: "
            f"{prev.shape} != {pos.shape}"
        )


def _check_vector_source_shape(
    array: np.ndarray,
    source: str,
    num_envs: int,
) -> None:
    if array.ndim != 3 or array.shape[-1] != 3 or array.shape[1] == 0:
        raise ValueError(
            f"{source} must have shape (num_envs, bodies, 3), "
            f"got {array.shape}"
        )
    if array.shape[0] != num_envs:
        raise ValueError(
            f"{source} environment count {array.shape[0]} != {num_envs}"
        )


def _sensed_array(values: Any, source: str) -> np.ndarray:
    try:
        return _to_numpy(values)
    except Exception as exc:
        raise RuntimeError(
            f"failed to convert {source} to a host array"
        ) from exc


def read_sensed(
    env,
    specs: dict[str, dict] | None = None,
    *,
    return_deformed: bool = True,
) -> dict[str, dict]:
    specs = sensed_specs(env) if specs is None else specs
    if not specs:
        return {}
    _pre_render(env, specs)
    frame = _SensedFrame(env, return_deformed)
    return {key: frame.read(spec) for key, spec in specs.items()}


def _pre_render(env, specs):
    names = tuple(dict.fromkeys(
        spec["source"] for spec in specs.values()
        if spec["modality"] in CAMERA_MODALITIES
        and spec["source"] in env.cfg.sensors.observe))
    if len(names) >= 2:
        pre_render_ovrtx_cameras(env, names)


class _SensedFrame:
    def __init__(self, env, deformed):
        self.env = env
        self.deformed = deformed
        self.mounts = {m.name: m for m in env.cfg.sensors.resolved_mounts()}
        self.now = now = simulation_time(env)
        self.timing = np.tile([[now, now, now, 1.0]], (int(env.num_envs), 1))
        self.cameras = {}
        self.pads = {}

    def read(self, spec):
        src, mod = spec["source"], spec["modality"]
        if mod in CAMERA_MODALITIES:
            return self._camera(src, mod)
        if mod == "audio_mel":
            return audio_source_sensed(self.env, src, self.timing)
        return self._pad(src, mod)

    def _camera(self, src, mod):
        if src not in self.env.cfg.sensors.observe:
            raise ValueError(f"required sensed view {src!r} is not observed")
        if src not in self.cameras:
            self.cameras[src] = self._sample_camera(src)
        sample = self.cameras[src]
        return dict(values=sample.values(mod), timing=sample.timing.copy(),
                    pose=sample.pose.copy())

    def _sample_camera(self, src):
        env = self.env
        profile = getattr(env.cfg.sensors, "depth_profile", "clean")
        return sample_camera(
            env.scene[camera_entity_name(src)], self.mounts[src].lens,
            self.now, step_id=int(env.sim.get_physics_step_count()),
            depth_profile=str(profile or "clean"), view_name=src)

    def _pad(self, src, mod):
        if mod not in ("tactile_rgb", "tactile_depth"):
            raise ValueError(f"unsupported sensed modality {mod!r}")
        if src not in self.pads:
            self.pads[src] = self._sample_pad(src)
        pose, samples = self.pads[src]
        return dict(values=_pad_values(samples, mod),
                    timing=self.timing.copy(), pose=pose.copy())

    def _sample_pad(self, src):
        sensor = self.env.scene[tactile_entity_name(src)]
        count = int(self.env.num_envs)
        if hasattr(sensor, "set_contact_force"):
            sensor.set_contact_force(_contact_force_for_pad(self.env, src))
        samples = [_read_tactile(sensor, i, self.deformed)
                   for i in range(count)]
        return _tactile_pose(sensor, src, count), samples


def _pad_values(samples, mod):
    if mod == "tactile_rgb":
        return np.stack([item.frame.rgb for item in samples])
    return np.stack([item.diagnostics.depth_m[..., None] for item in samples])


def _tactile_pose(sensor: Any, source: str, num_envs: int) -> np.ndarray:
    values = _read_pose_source(sensor, source)
    pose = _sensed_array(values, f"tactile pose source {source!r}")
    if pose.shape != (num_envs, 7):
        raise ValueError(
            f"tactile pose source {source!r} must have shape "
            f"({num_envs}, 7), got {pose.shape}"
        )
    return pose.astype(np.float32)


def _read_pose_source(sensor: Any, source: str) -> Any:
    pose_read = getattr(sensor, "pose_w", None)
    if not callable(pose_read):
        raise RuntimeError(
            f"declared tactile source {source!r} has no pose_w read"
        )
    try:
        return pose_read()
    except Exception as exc:
        raise RuntimeError(
            f"failed to read pose for declared tactile source {source!r}"
        ) from exc


def _read_tactile(
    sensor: Any,
    env_index: int,
    return_deformed: bool,
):
    backend = str(
        getattr(getattr(sensor, "cfg", None), "optical_backend", "")
        or ""
    ).strip().lower()
    if backend == "taxim":
        return sensor.read(env_index, return_deformed=return_deformed)
    return sensor.read(env_index)
