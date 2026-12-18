"""The task's declared sensed arrays across RGB, 3D Depth/PointCloud/Voxel, GelSight Tactile, and Audio."""
from __future__ import annotations

from typing import Any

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


def simulation_time(env) -> float:
    return float(env.sim.get_physics_step_count()) * float(env.cfg.sim.dt)


def policy_depth_views(env) -> tuple[str, ...]:
    """Return ONLY policy-observed (`role='observe'`) calibrated cameras (e.g. real-rig `scene` + `wrist`).

    Visualization/record cameras (such as `scene_side` with `role='record'`) are strictly excluded from
    policy 3D geometry fusion.
    """
    return tuple(env.cfg.sensors.observe)


def _contact_force_for_pad(env, pad_name: str) -> np.ndarray:
    """Read per-jaw contact force norm [N] for `pad_left` vs `pad_right` via unified `jaw_forces_6d`."""
    f6 = force_snapshot(env).jaws
    side = pad_name.lower()
    if "left" in side:
        return np.linalg.norm(f6[:, 0:3], axis=-1).astype(np.float32)
    if "right" in side:
        return np.linalg.norm(f6[:, 3:6], axis=-1).astype(np.float32)
    return (np.linalg.norm(f6[:, 0:3], axis=-1) + np.linalg.norm(f6[:, 3:6], axis=-1)).astype(np.float32)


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
                    _read_tactile(
                        sensor, env_index, return_deformed
                    )
                    for env_index in range(num_envs)
                ]
            sensor = tac_sensors[src]
            pose = _tactile_pose(sensor, src, num_envs)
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


def capture_multiview_3d(
    env,
    *,
    env_index: int = 0,
    views: tuple[str, ...] | None = None,
    sensed: dict[str, dict] | None = None,
    bounds: tuple[
        tuple[float, float, float], tuple[float, float, float]
    ] = DEFAULT_WORKSPACE_BOUNDS,
    voxel_leaf_m: float = 0.0035,
    voxel_size_m: float = 0.010,
    num_points: int | None = None,
    use_fps: bool = False,
    compute_voxels: bool = True,
    allow_record_views: bool = False,
    backend: str = "cuda",
    fuse: bool = True,
) -> tuple[
    list[CameraViewSample], FusedPointCloud | None, VoxelGrid3D | None
]:
    """Capture calibrated RGB-D views and fuse world XYZRGB and voxels.

    By default only observed cameras are fused. Record cameras require
    `allow_record_views=True`. Pass `sensed` to reuse sampled RGB, depth and
    pose without extra renders. `fuse=False` defers fusion to the caller.
    """
    mounts = {mount.name: mount for mount in env.cfg.sensors.resolved_mounts()}
    chosen = _capture_view_names(env, views, allow_record_views)
    origin = _capture_env_origin(env, int(env_index))
    cam_views = _capture_camera_views(
        env, chosen, mounts, sensed, int(env_index), origin,
    )
    if not fuse:
        return cam_views, None, None
    pc = fuse_multiview_pointcloud(
        cam_views, bounds=bounds, voxel_leaf_m=voxel_leaf_m,
        num_points=num_points, use_fps=use_fps, backend=backend,
    )
    vg = None
    if compute_voxels:
        vg = voxelize_pointcloud(pc, voxel_size_m=voxel_size_m, bounds=bounds)
    return cam_views, pc, vg


def _capture_view_names(
    env, views, allow_record_views: bool,
) -> tuple[str, ...]:
    observed = set(policy_depth_views(env))
    chosen = _choose_capture_views(env, views)
    if allow_record_views:
        return chosen
    _reject_record_views(chosen, observed)
    return chosen


def _choose_capture_views(env, views) -> tuple[str, ...]:
    if views is not None:
        return tuple(views)
    return policy_depth_views(env)


def _reject_record_views(chosen: tuple[str, ...], observed: set) -> None:
    non_observed = [view for view in chosen if view not in observed]
    if non_observed:
        raise ValueError(
            f"camera view(s) {non_observed} are visualization-only "
            f"(not in role='observe': {sorted(observed)}) and cannot be "
            "fused into policy 3D geometry; pass allow_record_views=True "
            "for offline visualization only"
        )


def _capture_env_origin(env, env_index: int) -> np.ndarray:
    try:
        origins = env.scene.env_origins
        raw = origins[env_index]
        value = _origin_array(raw)
        origin = np.asarray(value, dtype=np.float32)
    except Exception as exc:
        raise RuntimeError(
            f"failed to read scene.env_origins[{env_index}] for 3D capture"
        ) from exc
    if not _valid_origin(origin):
        raise RuntimeError(
            f"scene.env_origins[{env_index}] must be a finite XYZ triple"
        )
    return origin


def _origin_array(raw: Any) -> np.ndarray:
    if hasattr(raw, "detach"):
        return raw.detach().cpu().numpy()
    return np.asarray(raw)


def _valid_origin(origin: np.ndarray) -> bool:
    return origin.shape == (3,) and bool(np.isfinite(origin).all())


def _capture_camera_views(
    env, chosen: tuple[str, ...], mounts: dict, sensed: dict | None,
    env_index: int, env_origin: np.ndarray,
) -> list[CameraViewSample]:
    now = simulation_time(env)
    cam_views: list[CameraViewSample] = []
    for name in chosen:
        mount = mounts[name]
        rgb_arr, depth_arr, pose_arr = _capture_view_arrays(
            env, name, mount, sensed, env_index, now,
        )
        pose_local = np.asarray(pose_arr, dtype=np.float32).copy()
        pose_local[:3] -= env_origin
        cam_views.append(CameraViewSample(
            name=name, rgb=rgb_arr, depth=depth_arr, pose_w=pose_local,
            lens=mount.lens,
            max_range=(
                float(mount.lens.far)
                if getattr(mount.lens, "far", None) else 3.0
            ),
        ))
    return cam_views


def _capture_view_arrays(
    env, name: str, mount: Any, sensed: dict | None,
    env_index: int, now: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    available = sensed is not None and f"depth:{name}" in sensed
    if available and f"camera:{name}" in sensed:
        rgb = sensed[f"camera:{name}"]["values"][env_index]
        pair = sensed[f"depth:{name}"]["values"][env_index]
        pose = sensed[f"depth:{name}"]["pose"][env_index]
    else:
        sample = sample_camera(
            env.scene[camera_entity_name(name)], mount.lens, now,
            step_id=int(env.sim.get_physics_step_count()),
            depth_profile=str(
                getattr(env.cfg.sensors, "depth_profile", "clean") or "clean"
            ),
            view_name=name,
        )
        rgb = sample.values("rgb")[env_index]
        pair = sample.values("depth")[env_index]
        pose = sample.pose[env_index]
    depth = np.where(pair[..., 1] > 0.5, pair[..., 0], 0.0).astype(np.float32)
    return rgb, depth, pose
