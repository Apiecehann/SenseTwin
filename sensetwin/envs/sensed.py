"""The task's declared sensed arrays across RGB, 3D Depth/PointCloud/Voxel, GelSight Tactile, and Audio."""
from __future__ import annotations

from typing import Literal

import numpy as np

from sensetwin.envs.audio_sensed import (
    audio_source_sensed,
    capture_automatic_audio,
)
from sensetwin.envs.audio_source import prepare_audio_source, select_speed_per_env
from sensetwin.sensors.audio.audio_pose import resolve_audio_poses
from sensetwin.sensors.audio.audio_sensor import audio_entity_name
from sensetwin.sensors.vision.camera import camera_entity_name, pre_render_ovrtx_cameras
from sensetwin.sensors.vision.camera_sample import sample_camera
from sensetwin.sensors.geometry.geometry_3d import DEFAULT_WORKSPACE_BOUNDS, CameraViewSample, FusedPointCloud, VoxelGrid3D, fuse_multiview_pointcloud, voxelize_pointcloud
from sensetwin.sensors.tactile.tactile import tactile_entity_name

CAMERA_MODALITIES = {
    "rgb": ("camera", 3, "uint8", "sRGB", "image"),
    "depth": ("depth", 2, "float32", "m,valid", "ray_distance"),
    "pointcloud": ("pointcloud", 4, "float32", "m,m,m,valid", "camera_opengl"),
}
SENSED_STORAGES = ("all", "frame", "scalar")
FRAME_MODALITIES = ("rgb", "tactile_rgb")


def simulation_time(env) -> float:
    return float(env.sim.get_physics_step_count()) * float(env.cfg.sim.dt)


def policy_depth_views(env) -> tuple[str, ...]:
    """Return ONLY policy-observed (`role='observe'`) calibrated cameras (e.g. real-rig `scene` + `wrist`).

    Visualization/record cameras (such as `scene_side` with `role='record'`) are strictly excluded from
    policy 3D geometry fusion.
    """
    return tuple(env.cfg.sensors.observe)


def _to_numpy(arr) -> np.ndarray:
    """Convert Warp arrays / ProxyArrays, Torch tensors, or NumPy arrays cleanly to host ndarray."""
    if hasattr(arr, "torch"):
        return arr.torch.detach().cpu().numpy()
    if hasattr(arr, "detach"):
        return arr.detach().cpu().numpy()
    if hasattr(arr, "warp") and hasattr(arr.warp, "numpy"):
        return np.asarray(arr.warp.numpy())
    if hasattr(arr, "numpy"):
        return np.asarray(arr.numpy())
    return np.asarray(arr)


def _soft_pad_forces_6d(env) -> np.ndarray:
    """Read exact Newton VBD soft-pad 3D world contact forces `(E, 6)` `[left_xyz, right_xyz]` [N]."""
    num_envs = int(env.num_envs)
    out = np.zeros((num_envs, 6), dtype=np.float32)
    try:
        for name in getattr(env.cfg.sensors, "tactile_observe", ()):
            ent = tactile_entity_name(name)
            if ent not in env.scene.keys():
                continue
            sensor = env.scene[ent]
            if not hasattr(sensor, "contact_force_w"):
                continue
            fw = np.asarray(sensor.contact_force_w(), dtype=np.float32).reshape(num_envs, 3)
            low = str(name).lower()
            if "right" in low:
                out[:, 3:6] += fw
            else:
                out[:, 0:3] += fw
    except Exception:
        pass
    return out


def _contact_force_per_env(env) -> np.ndarray:
    """Read total net contact force norm [N] per environment (rigid ContactSensor + VBD soft pads)."""
    num_envs = int(env.num_envs)
    native = getattr(env, "contact_force_per_env", None)
    if callable(native):
        values = _to_numpy(native())
        return np.asarray(values, dtype=np.float32).reshape(num_envs)
    total = np.zeros((num_envs,), dtype=np.float32)
    try:
        if "contact" in env.scene.keys():
            nf = env.scene["contact"].data.net_forces_w  # (E, B, 3)
            if nf is not None:
                arr = _to_numpy(nf)
                total += np.linalg.norm(arr, axis=-1).sum(axis=-1).astype(np.float32).reshape(num_envs)
    except Exception:
        pass
    soft6 = _soft_pad_forces_6d(env)
    total += (np.linalg.norm(soft6[:, 0:3], axis=-1) + np.linalg.norm(soft6[:, 3:6], axis=-1)).astype(np.float32)
    return total


def jaw_forces_6d(env) -> np.ndarray:
    """Unified name-aware 6D world jaw contact forces `(E, 6)` `[left_xyz, right_xyz]` [N].

    Combines rigid `ContactSensor` net forces with Newton VBD soft-pad reaction forces (`TactileSensor.contact_force_w`),
    shared across tactile force compliance (`tasks/sensed.py`), dataset export (`tools/osl_run.py`),
    and live closed-loop policy inference (`policy/adapter_observations.py`) so all three agree identically.
    """
    num_envs = int(env.num_envs)
    out = np.zeros((num_envs, 6), dtype=np.float32)
    try:
        if "contact" in env.scene.keys():
            cs = env.scene["contact"]
            nf = cs.data.net_forces_w  # (E, B, 3)
            if nf is not None:
                arr = _to_numpy(nf)
                if arr.ndim == 3 and arr.shape[1] > 0:
                    bnames = list(getattr(cs, "sensor_names", None) or getattr(cs, "body_names", []) or [])
                    if len(bnames) == arr.shape[1]:
                        left_idx = [i for i, bn in enumerate(bnames) if "left" in str(bn).lower()]
                        right_idx = [i for i, bn in enumerate(bnames) if "right" in str(bn).lower()]
                        if left_idx or right_idx:
                            if left_idx:
                                out[:, 0:3] = arr[:, left_idx, :].sum(axis=1)
                            if right_idx:
                                out[:, 3:6] = arr[:, right_idx, :].sum(axis=1)
                        else:
                            half = arr.shape[1] // 2
                            out[:, 0:3] = arr[:, :half, :].sum(axis=1)
                            out[:, 3:6] = arr[:, half:, :].sum(axis=1)
                    elif arr.shape[1] >= 4:
                        half = arr.shape[1] // 2
                        out[:, 0:3] = arr[:, :half, :].sum(axis=1)
                        out[:, 3:6] = arr[:, half:, :].sum(axis=1)
                    elif arr.shape[1] >= 2:
                        out[:, 0:3] = arr[:, 0, :]
                        out[:, 3:6] = arr[:, -1, :]
                    else:
                        out[:, 0:3] = arr[:, 0, :]
    except Exception:
        pass
    out += _soft_pad_forces_6d(env)
    return out.astype(np.float32)


def _contact_force_for_pad(env, pad_name: str) -> np.ndarray:
    """Read per-jaw contact force norm [N] for `pad_left` vs `pad_right` via unified `jaw_forces_6d`."""
    f6 = jaw_forces_6d(env)
    side = pad_name.lower()
    if "left" in side:
        return np.linalg.norm(f6[:, 0:3], axis=-1).astype(np.float32)
    if "right" in side:
        return np.linalg.norm(f6[:, 3:6], axis=-1).astype(np.float32)
    return (np.linalg.norm(f6[:, 0:3], axis=-1) + np.linalg.norm(f6[:, 3:6], axis=-1)).astype(np.float32)


def _velocity_speed_numpy(data, num_envs: int) -> np.ndarray | None:
    names = ("body_link_lin_vel_w", "body_com_lin_vel_w", "body_lin_vel_w")
    values = (getattr(data, name, None) for name in names)
    velocity = next((value for value in values if value is not None), None)
    if velocity is None:
        return None
    values = _to_numpy(velocity)
    return np.linalg.norm(values, axis=-1).max(axis=-1).astype(
        np.float32
    ).reshape(num_envs)


def _same_position_shape(previous, position) -> bool:
    return previous is not None and previous.shape == position.shape


def _valid_position_duration(duration: float) -> bool:
    return 1.0e-5 < duration < 1.0


def _position_history_valid(previous, position, duration: float) -> bool:
    return _same_position_shape(previous, position) and (
        _valid_position_duration(duration)
    )


def _position_speed_numpy(env, num_envs: int) -> np.ndarray | None:
    data = env.scene["robot"].data
    raw = getattr(data, "body_link_pos_w", None)
    if raw is None:
        return None
    position = _to_numpy(raw).astype(np.float32)
    now = simulation_time(env)
    previous = getattr(env, "_sensed_prev_robot_pos", None)
    previous_time = float(getattr(env, "_sensed_prev_robot_t", -1.0))
    env._sensed_prev_robot_pos = position.copy()
    env._sensed_prev_robot_t = float(now)
    duration = float(now) - previous_time
    if not _position_history_valid(previous, position, duration):
        return np.zeros((num_envs,), dtype=np.float32)
    displacement = np.linalg.norm(position - previous, axis=-1).max(axis=-1)
    return (displacement / duration).astype(np.float32).reshape(num_envs)


def _robot_speeds(env, num_envs: int):
    if "robot" not in env.scene.keys():
        return None, None
    data = env.scene["robot"].data
    return (
        _velocity_speed_numpy(data, num_envs),
        _position_speed_numpy(env, num_envs),
    )


def _ee_speed_per_env(env) -> np.ndarray:
    """Read peak robot speed with lane-local position fallback."""
    num_envs = int(env.num_envs)
    try:
        velocity_speed, position_speed = _robot_speeds(env, num_envs)
    except Exception:
        return np.zeros((num_envs,), dtype=np.float32)
    if velocity_speed is None and position_speed is None:
        return np.zeros((num_envs,), dtype=np.float32)
    return select_speed_per_env(velocity_speed, position_speed)


def sensed_specs(
    env,
    *,
    modalities: tuple[str, ...] | None = None,
    storage: Literal["all", "frame", "scalar"] = "all",
) -> dict[str, dict]:
    """Returns declared sensed arrays, optionally for one storage layer."""
    if storage not in SENSED_STORAGES:
        raise ValueError(
            f"storage must be one of {SENSED_STORAGES}, got {storage!r}"
        )
    sensors = env.cfg.sensors
    active_mods = tuple(sensors.modalities) if modalities is None else tuple(modalities)
    has_non_rgb = (
        bool(sensors.record_samples)
        or active_mods != ("rgb",)
        or bool(sensors.tactile_observe)
        or bool(sensors.audio_observe)
    )
    if not has_non_rgb:
        return {}
    mounts = {mount.name: mount for mount in sensors.resolved_mounts()}
    result: dict[str, dict] = {}
    for modality in active_mods:
        group, channels, dtype, units, frame = CAMERA_MODALITIES[modality]
        for view in sensors.observe:
            lens = mounts[view].lens
            result[f"{group}:{view}"] = {
                "group": group, "source": view, "modality": modality,
                "shape": [lens.height, lens.width, channels], "dtype": dtype,
                "storage": "frame" if modality in FRAME_MODALITIES else "scalar",
                "units": units, "coordinate_frame": frame, "privileged": False,
                "lens": lens.to_dict(), "clock": "simulation_seconds",
                "timing": ["acquired", "available", "decision", "valid"],
                "pose": "camera_to_world_position_m_quaternion_xyzw",
                "sampling": "all_pixels_row_major",
            }
    for name in sensors.tactile_observe:
        entry = sensors.entry(name)
        h = 64 if entry is None or entry.height is None else int(entry.height)
        w = 64 if entry is None or entry.width is None else int(entry.width)
        result[f"tactile:{name}"] = {
            "group": "tactile", "source": name, "modality": "tactile_rgb",
            "shape": [h, w, 3], "dtype": "uint8",
            "storage": "frame",
            "units": "sRGB", "coordinate_frame": "pad_local", "privileged": False,
            "clock": "simulation_seconds",
            "timing": ["acquired", "available", "decision", "valid"],
            "pose": "pad_to_world_position_m_quaternion_xyzw",
            "sampling": "all_pixels_row_major",
        }
        result[f"tactile_depth:{name}"] = {
            "group": "tactile_depth", "source": name, "modality": "tactile_depth",
            "shape": [h, w, 1], "dtype": "float32",
            "storage": "scalar",
            "units": "m", "coordinate_frame": "pad_local", "privileged": False,
            "clock": "simulation_seconds",
            "timing": ["acquired", "available", "decision", "valid"],
            "pose": "pad_to_world_position_m_quaternion_xyzw",
            "sampling": "all_pixels_row_major",
        }
    for name in sensors.audio_observe:
        entry = sensors.entry(name)
        n_mels = 64 if entry is None or entry.n_mels is None else int(entry.n_mels)
        n_frames = 16
        result[f"audio:{name}"] = {
            "group": "audio", "source": name, "modality": "audio_mel",
            "shape": [n_mels, n_frames, 1], "dtype": "float32",
            "storage": "scalar",
            "units": "log_mel", "coordinate_frame": "world_mic", "privileged": False,
            "clock": "simulation_seconds",
            "timing": ["acquired", "available", "decision", "valid"],
            "pose": "mic_to_world_position_m_quaternion_xyzw",
            "sampling": "causal_rolling_window",
        }
    if storage == "all":
        return result
    return {
        key: spec
        for key, spec in result.items()
        if spec["storage"] == storage
    }


def read_sensed(env, specs: dict[str, dict] | None = None) -> dict[str, dict]:
    specs = sensed_specs(env) if specs is None else specs
    if not specs:
        return {}
    mounts = {mount.name: mount for mount in env.cfg.sensors.resolved_mounts()}
    now = simulation_time(env)
    num_envs = int(env.num_envs)
    cam_samples = {}
    tac_sensors = {}
    tac_reads = {}
    aud_sensors = {}
    force_n = None
    ee_speed = None

    output: dict[str, dict] = {}
    default_timing = np.tile(np.array([[now, now, now, 1.0]], dtype=np.float64), (num_envs, 1))
    default_pose = np.tile(np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32), (num_envs, 1))

    cam_views_to_read = tuple(
        dict.fromkeys(
            spec["source"]
            for spec in specs.values()
            if spec["modality"] in CAMERA_MODALITIES and spec["source"] in env.cfg.sensors.observe
        )
    )
    if len(cam_views_to_read) >= 2:
        pre_render_ovrtx_cameras(env, cam_views_to_read)

    for key, spec in specs.items():
        mod = spec["modality"]
        src = spec["source"]
        if mod in CAMERA_MODALITIES:
            if src not in env.cfg.sensors.observe:
                raise ValueError(f"required sensed view {src!r} is not observed")
            if src not in cam_samples:
                step_id = int(env.sim.get_physics_step_count())
                d_prof = str(getattr(env.cfg.sensors, "depth_profile", "clean") or "clean")
                cam_samples[src] = sample_camera(
                    env.scene[camera_entity_name(src)],
                    mounts[src].lens,
                    now,
                    step_id=step_id,
                    depth_profile=d_prof,
                    view_name=src,
                )
            s = cam_samples[src]
            output[key] = {"values": s.values(mod), "timing": s.timing.copy(), "pose": s.pose.copy()}
        elif mod in ("tactile_rgb", "tactile_depth"):
            if src not in tac_sensors:
                sensor = env.scene[tactile_entity_name(src)]
                if hasattr(sensor, "set_contact_force"):
                    sensor.set_contact_force(_contact_force_for_pad(env, src))
                tac_sensors[src] = sensor
                tac_reads[src] = [
                    sensor.read(env_index)
                    for env_index in range(num_envs)
                ]
            sensor = tac_sensors[src]
            pose = sensor.pose_w() if hasattr(sensor, "pose_w") else default_pose.copy()
            if mod == "tactile_rgb":
                vals = np.stack(
                    [item.frame.rgb for item in tac_reads[src]],
                    axis=0,
                )
            else:
                vals = np.stack(
                    [
                        item.diagnostics.depth_m[..., None]
                        for item in tac_reads[src]
                    ],
                    axis=0,
                )
            output[key] = {"values": vals, "timing": default_timing.copy(), "pose": pose.astype(np.float32)}
        elif mod == "audio_mel":
            if src not in aud_sensors:
                sensor = env.scene[audio_entity_name(src)]
                sensor.set_pose_w(
                    resolve_audio_poses(
                        env,
                        bind=sensor.cfg.bind,
                        pos=sensor.cfg.pos,
                        rot=sensor.cfg.rot,
                    )
                )
                # Capture before online ingest. Scripted callers read before
                # reset; upstream step may already have reset terminated envs.
                runtime = getattr(env, "_audio_source_runtime", None)
                if runtime is not None:
                    prepare_audio_source(env)
                    capture_automatic_audio(env, now)
                    output[key] = audio_source_sensed(
                        env, src, default_timing
                    )
                    aud_sensors[src] = sensor
                    continue
                if force_n is None:
                    force_n = _contact_force_per_env(env)
                if ee_speed is None:
                    ee_speed = _ee_speed_per_env(env)
                capture_automatic_audio(env, now)
                sensor.ingest(now, force_n, ee_speed)
                aud_sensors[src] = sensor
            sensor = aud_sensors[src]
            output[key] = {
                "values": sensor.frames_mel(),
                "timing": default_timing.copy(),
                "pose": sensor.pose_w(),
            }
        else:
            raise ValueError(f"unsupported sensed modality {mod!r} for key {key!r}")
    return output


def capture_multiview_3d(
    env,
    *,
    env_index: int = 0,
    views: tuple[str, ...] | None = None,
    sensed: dict[str, dict] | None = None,
    bounds: tuple[tuple[float, float, float], tuple[float, float, float]] = DEFAULT_WORKSPACE_BOUNDS,
    voxel_leaf_m: float = 0.0035,
    voxel_size_m: float = 0.010,
    num_points: int | None = None,
    use_fps: bool = False,
    compute_voxels: bool = True,
    allow_record_views: bool = False,
) -> tuple[list[CameraViewSample], FusedPointCloud, VoxelGrid3D | None]:
    """Capture calibrated multi-view RGB-D frames from `env` and fuse into world PointCloud + 3D VoxelGrid.

    By default only fuses real-rig `role='observe'` cameras (`policy_depth_views(env)`, e.g. `scene` + `wrist`).
    Visualization-only `role='record'` cameras are refused unless `allow_record_views=True` is explicitly set.
    Pass `sensed` (output of `read_sensed(env)`) to reuse already-sampled RGB/depth/pose with zero extra renders.
    """
    mounts = {mount.name: mount for mount in env.cfg.sensors.resolved_mounts()}
    observed_set = set(policy_depth_views(env))
    chosen = tuple(views) if views is not None else policy_depth_views(env)
    if not allow_record_views:
        non_obs = [v for v in chosen if v not in observed_set]
        if non_obs:
            raise ValueError(
                f"camera view(s) {non_obs} are visualization-only (not in role='observe': {sorted(observed_set)}) "
                f"and cannot be fused into policy 3D geometry; pass allow_record_views=True for offline visualization only"
            )
    now = simulation_time(env)
    e = int(env_index)
    env_origin = np.zeros(3, dtype=np.float32)
    try:
        orig = env.scene.env_origins[e]
        env_origin = (
            orig.detach().cpu().numpy().astype(np.float32)
            if hasattr(orig, "detach")
            else np.asarray(orig, dtype=np.float32)
        )
    except Exception:
        pass
    cam_views: list[CameraViewSample] = []
    for name in chosen:
        mount = mounts[name]
        if sensed is not None and f"camera:{name}" in sensed and f"depth:{name}" in sensed:
            rgb_arr = sensed[f"camera:{name}"]["values"][e]
            d_pair = sensed[f"depth:{name}"]["values"][e]  # (H, W, 2): [depth_m, valid]
            depth_arr = np.where(d_pair[..., 1] > 0.5, d_pair[..., 0], 0.0).astype(np.float32)
            pose_arr = sensed[f"depth:{name}"]["pose"][e]
        else:
            step_id = int(env.sim.get_physics_step_count())
            d_prof = str(getattr(env.cfg.sensors, "depth_profile", "clean") or "clean")
            sample = sample_camera(
                env.scene[camera_entity_name(name)],
                mount.lens,
                now,
                step_id=step_id,
                depth_profile=d_prof,
                view_name=name,
            )
            rgb_arr = sample.values("rgb")[e]
            d_pair = sample.values("depth")[e]
            depth_arr = np.where(d_pair[..., 1] > 0.5, d_pair[..., 0], 0.0).astype(np.float32)
            pose_arr = sample.pose[e]
        pose_local = np.asarray(pose_arr, dtype=np.float32).copy()
        pose_local[:3] -= env_origin
        cam_views.append(
            CameraViewSample(
                name=name,
                rgb=rgb_arr,
                depth=depth_arr,
                pose_w=pose_local,
                lens=mount.lens,
                max_range=float(mount.lens.far) if getattr(mount.lens, "far", None) else 3.0,
            )
        )
    pc = fuse_multiview_pointcloud(
        cam_views,
        bounds=bounds,
        voxel_leaf_m=voxel_leaf_m,
        num_points=num_points,
        use_fps=use_fps,
    )
    vg = voxelize_pointcloud(pc, voxel_size_m=voxel_size_m, bounds=bounds) if compute_voxels else None
    return cam_views, pc, vg
