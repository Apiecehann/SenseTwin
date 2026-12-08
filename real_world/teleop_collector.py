"""30 Hz SpaceMouse teleoperation collector writing `scripts/train.py`-compatible HDF5 archives."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Any
import h5py
import numpy as np

from real_world.aligner import SenseTwinObservationAligner
from real_world.interfaces import RealCartesianArm, RealRGBDCamera, RealTactileSensor, RealTeleopDevice
from real_world.rotation import matrix_to_quat_xyzw, rotvec_to_matrix
from real_world.specs import CameraCalibration, RealObservationFrame
from sensetwin.sensors.tactile.tactile_frame import TactileFrame

_STAGING_GROUP = "_staging_episode"


@dataclass(slots=True)
class RealEpisodeBuffer:
    """In-memory synchronized trajectory buffer for one real-world teleoperation episode."""

    timestamps_s: list[float] = field(default_factory=list)
    states: list[np.ndarray] = field(default_factory=list)
    actions: list[np.ndarray] = field(default_factory=list)
    eef_states_8d: list[np.ndarray] = field(default_factory=list)
    images: dict[str, list[np.ndarray]] = field(default_factory=dict)
    sensor_steps: dict[str, dict[int, tuple[np.ndarray, float]]] = field(default_factory=dict)
    sensor_poses: dict[str, dict[int, np.ndarray]] = field(default_factory=dict)
    measured_hz: float = 0.0

    @property
    def num_steps(self) -> int:
        return len(self.states)

    def append_step(
        self,
        *,
        decision_rel_s: float,
        state: np.ndarray,
        action: np.ndarray,
        eef_state_8d: np.ndarray | None,
        images: dict[str, np.ndarray],
        sensors: dict[str, np.ndarray],
        sensor_acq_rel_s: dict[str, float] | None = None,
        tool_pose_7d: np.ndarray | None = None,
    ) -> None:
        step_idx = len(self.states)
        dec_t = max(0.0, float(decision_rel_s))
        self.timestamps_s.append(dec_t)
        self.states.append(np.asarray(state, dtype=np.float32).copy())
        self.actions.append(np.asarray(action, dtype=np.float32).copy())
        if eef_state_8d is not None:
            self.eef_states_8d.append(np.asarray(eef_state_8d, dtype=np.float32).copy())
        for view, img in images.items():
            self.images.setdefault(view, []).append(np.array(img, dtype=np.uint8, copy=True))
        acq_map = sensor_acq_rel_s or {}
        default_pose = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        ee_pose7 = default_pose if tool_pose_7d is None else np.asarray(tool_pose_7d, dtype=np.float32).reshape(7)
        for key, val in sensors.items():
            acq_t = min(dec_t, max(0.0, float(acq_map.get(key, dec_t))))
            self.sensor_steps.setdefault(key, {})[step_idx] = (np.array(val, copy=True), acq_t)
            pose_row = default_pose if key.startswith("pointcloud") else ee_pose7
            self.sensor_poses.setdefault(key, {})[step_idx] = pose_row.copy()


class RealTeleopCollector:
    """Synchronized 30 Hz physical teleoperation loop saving directly to `scripts/train.py` HDF5 format.

    Supports two `scripts/train.py`-compatible (`representation='absolute'`) action spaces:
    - `'joint'`: 8D `observation.state` `[q0..q6, grip_width_m]` and 8D `action`
      `[post_step_q0..q6, symmetric_grip_cmd]` (`[-1=closed, +1=open]`).
    - `'ee'`: 8D `observation.state` `[x, y, z, qx, qy, qz, qw, grip_width_m]` and 8D `action`
      `[target_x, target_y, target_z, target_qx, target_qy, target_qz, target_qw, symmetric_grip_cmd]`
      computed from the actual workspace-bounded Cartesian command sent to the arm.
    """

    def __init__(
        self,
        arm: RealCartesianArm,
        teleop: RealTeleopDevice,
        *,
        cameras: dict[str, RealRGBDCamera] | None = None,
        tactile_pads: dict[str, RealTactileSensor] | None = None,
        aligner: SenseTwinObservationAligner | None = None,
        calibrations: dict[str, CameraCalibration] | None = None,
        hz: float = 30.0,
        action_space: str = "joint",
    ) -> None:
        if action_space not in ("joint", "ee"):
            raise ValueError(
                f"action_space must be 'joint' or 'ee' (both exported as train.py-compatible "
                f"representation='absolute'); got {action_space!r}"
            )
        self.arm = arm
        self.teleop = teleop
        self.cameras = cameras or {}
        self.tactile_pads = tactile_pads or {}
        self.aligner = aligner or SenseTwinObservationAligner()
        self.calibrations = calibrations
        self.hz = float(hz)
        self.action_space = action_space
        self._gripper_cmd: float = 1.0  # +1.0 open, -1.0 closed

    def record_episode(
        self,
        max_steps: int,
        *,
        stop_predicate: Any = None,
    ) -> RealEpisodeBuffer:
        """Run up to `max_steps` teleop steps at `self.hz` and return the captured `RealEpisodeBuffer`."""
        if max_steps < 1:
            raise ValueError(f"max_steps must be positive; got {max_steps}")
        reset_fn = getattr(self.teleop, "reset_episode_state", None)
        if callable(reset_fn):
            reset_fn()

        buf = RealEpisodeBuffer()
        period = 1.0 / max(self.hz, 1e-3)
        t0 = time.monotonic()
        try:
            for step_idx in range(int(max_steps)):
                if callable(stop_predicate) and bool(stop_predicate()):
                    break
                step_obs_mono = time.monotonic()
                q, grip_m, ee_to_base = self.arm.read_state()
                flange_to_base = None
                flange_fn = getattr(self.arm, "read_flange_pose", None)
                if callable(flange_fn):
                    flange_to_base = flange_fn()
                wrench = None
                wrench_fn = getattr(self.arm, "read_external_wrench", None)
                if callable(wrench_fn):
                    wrench = wrench_fn()

                sensor_acq_rel_s: dict[str, float] = {}
                rgb, depth = {}, {}
                for view_name, cam in self.cameras.items():
                    latest_fn = getattr(cam, "latest", None)
                    latest_item = latest_fn() if callable(latest_fn) else None
                    c_rgb, c_dep = cam.read_rgbd()
                    rgb[view_name] = c_rgb
                    depth[view_name] = c_dep
                    if latest_item is not None:
                        sensor_acq_rel_s["pointcloud_fused:workspace"] = max(
                            0.0, float(latest_item.timestamp_s) - t0
                        )

                tactile = {}
                for pad_name, pad in self.tactile_pads.items():
                    latest_fn = getattr(pad, "latest", None)
                    latest_item = latest_fn() if callable(latest_fn) else None
                    tactile[pad_name] = TactileFrame(rgb=pad.read_tactile_rgb())
                    if latest_item is not None:
                        sensor_acq_rel_s[f"tactile:{pad_name}"] = max(
                            0.0, float(latest_item.timestamp_s) - t0
                        )

                if wrench is not None:
                    sensor_acq_rel_s["force:ee_wrench_6d"] = max(0.0, step_obs_mono - t0)

                max_grip_m = float(getattr(self.arm, "gripper_max_width_m", 0.085))
                obs_frame = RealObservationFrame(
                    timestamp_s=step_obs_mono,
                    joint_pos=q,
                    gripper_width=grip_m,
                    rgb=rgb,
                    depth_m=depth,
                    tactile=tactile,
                    ee_to_base=ee_to_base,
                    flange_to_base=flange_to_base,
                    ee_wrench_6d=wrench,
                    gripper_max_width_m=max_grip_m,
                )
                aligned = self.aligner.align_frame(obs_frame, calibrations=self.calibrations)

                dpos, drot, grip_evt = self.teleop.read_teleop(ee_to_base=ee_to_base)
                if grip_evt == "open":
                    self._gripper_cmd = 1.0
                elif grip_evt == "close":
                    self._gripper_cmd = -1.0

                decision_mono = time.monotonic()
                decision_rel_s = max(0.0, decision_mono - t0)
                raw_delta_7d = np.concatenate(
                    [dpos, drot, np.array([self._gripper_cmd], dtype=np.float32)]
                ).astype(np.float32)
                sent_ret = self.arm.send_cartesian_delta(raw_delta_7d)
                bounded_delta = (
                    raw_delta_7d
                    if sent_ret is None
                    else np.asarray(sent_ret, dtype=np.float32).reshape(7)
                )

                # Wait for the step period BEFORE sampling post-step joints in `joint` mode so live
                # asynchronous telemetry reflects the realized control interval rather than the pre-command packet.
                rem = (t0 + (step_idx + 1) * period) - time.monotonic()
                if rem > 0.0:
                    time.sleep(rem)

                eef_8d = aligned.get("observation.eef_quat_xyzw")
                tool_pose_7d = None if eef_8d is None else np.asarray(eef_8d[:7], dtype=np.float32)

                if self.action_space == "ee":
                    if ee_to_base is None or eef_8d is None:
                        raise ValueError("action_space='ee' requires live 4x4 ee_to_base from the arm")
                    state_vec = np.asarray(eef_8d, dtype=np.float32)
                    recorded_act = _compose_absolute_ee_target(ee_to_base, bounded_delta)
                else:
                    state_vec = np.asarray(aligned["observation.state"], dtype=np.float32)
                    q_after, _, _ = self.arm.read_state()
                    recorded_act = np.concatenate(
                        [
                            np.asarray(q_after, dtype=np.float32).reshape(7),
                            np.array([float(bounded_delta[6])], dtype=np.float32),
                        ]
                    ).astype(np.float32)

                buf.append_step(
                    decision_rel_s=decision_rel_s,
                    state=state_vec,
                    action=recorded_act,
                    eef_state_8d=eef_8d,
                    images=aligned.get("images", {}),
                    sensors=aligned.get("sensors", {}),
                    sensor_acq_rel_s=sensor_acq_rel_s,
                    tool_pose_7d=tool_pose_7d,
                )
        finally:
            elapsed = max(1e-6, time.monotonic() - t0)
            if buf.num_steps > 0:
                buf.measured_hz = round(buf.num_steps / elapsed, 2)
            stop_fn = getattr(self.arm, "stop_motion", None)
            if callable(stop_fn):
                stop_fn(hold=False)
        return buf


def _compose_absolute_ee_target(ee_to_base: np.ndarray, bounded_delta_7d: np.ndarray) -> np.ndarray:
    """Compose 8D absolute base-frame target `[tx, ty, tz, tqx, tqy, tqz, tqw, symmetric_grip_cmd]`."""
    pose = np.asarray(ee_to_base, dtype=np.float64).reshape(4, 4)
    delta = np.asarray(bounded_delta_7d, dtype=np.float64).reshape(7)
    target_pos = (pose[:3, 3] + delta[:3]).astype(np.float32)
    target_rot = rotvec_to_matrix(delta[3:6]).astype(np.float64) @ pose[:3, :3]
    target_quat = matrix_to_quat_xyzw(target_rot)
    return np.concatenate(
        [target_pos, target_quat, np.array([float(np.clip(delta[6], -1.0, 1.0))], dtype=np.float32)]
    ).astype(np.float32)


def append_episode_to_hdf5(
    h5_path: str | Path,
    episode: RealEpisodeBuffer,
    *,
    task_id: str = "real_franka_teleop",
    robot_name: str = "franka_robotiq",
    tactile_type: str = "none",
    control_hz: float = 30.0,
    action_space: str = "joint",
    success: bool = False,
    joint_count: int = 7,
) -> int:
    """Atomically stage, validate, and append one `RealEpisodeBuffer` to `h5_path`.

    Produces archives verified directly by `sensetwin.learning.export.read_dataset` and `scripts/train.py`.
    Returns the saved 0-based `episode_XXXX` index.
    """
    if episode.num_steps < 1:
        raise ValueError("Cannot save an empty teleoperation episode")
    if action_space not in ("joint", "ee"):
        raise ValueError(f"action_space must be 'joint' or 'ee'; got {action_space!r}")

    states = np.asarray(np.stack(episode.states), dtype=np.float32)
    actions = np.asarray(np.stack(episode.actions), dtype=np.float32)
    timestamps = np.asarray(episode.timestamps_s, dtype=np.float64)
    num_steps = int(states.shape[0])
    if actions.shape[0] != num_steps or timestamps.shape[0] != num_steps:
        raise ValueError(
            f"Mismatched episode row counts: states={states.shape[0]}, "
            f"actions={actions.shape[0]}, timestamps={timestamps.shape[0]}"
        )
    for view_name, frames in episode.images.items():
        if len(frames) != num_steps:
            raise ValueError(
                f"Camera view {view_name!r} has {len(frames)} frames for a {num_steps}-step episode"
            )

    path = Path(h5_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if path.is_file() else "w"
    with h5py.File(path, mode) as hf:
        if _STAGING_GROUP in hf:
            del hf[_STAGING_GROUP]

        existing_indices = _existing_episode_indices(hf)
        ep_index = (max(existing_indices) + 1) if existing_indices else 0
        total_episodes = len(existing_indices) + 1

        candidate_manifest = _build_real_manifest(
            task_id=task_id,
            robot_name=robot_name,
            tactile_type=tactile_type,
            state_dim=int(states.shape[1]),
            action_dim=int(actions.shape[1]),
            num_episodes=total_episodes,
            fps=float(control_hz),
            action_space=action_space,
            joint_count=joint_count,
        )
        if "manifest" in hf.attrs and existing_indices:
            _validate_compatible_manifest(json.loads(hf.attrs["manifest"]), candidate_manifest)

        staging = hf.create_group(_STAGING_GROUP)
        try:
            staging.create_dataset("observation.state", data=states, compression="gzip", compression_opts=1)
            staging.create_dataset("action", data=actions, compression="gzip", compression_opts=1)
            staging.create_dataset("timestamp", data=timestamps)
            if episode.eef_states_8d and len(episode.eef_states_8d) == num_steps:
                staging.create_dataset(
                    "observation.eef_state",
                    data=np.asarray(np.stack(episode.eef_states_8d), dtype=np.float32),
                    compression="gzip",
                    compression_opts=1,
                )

            for view_name, frames in episode.images.items():
                if frames:
                    staging.create_dataset(
                        f"observation.images.{view_name}",
                        data=np.asarray(np.stack(frames), dtype=np.uint8),
                        compression="gzip",
                        compression_opts=1,
                    )

            if episode.sensor_steps:
                _write_aligned_sensors(staging, episode, timestamps)

            staging.attrs["meta"] = json.dumps(
                {
                    "index": ep_index,
                    "task": task_id,
                    "task_id": task_id,
                    "source": "real_world_teleop",
                    "tactile_type": tactile_type,
                    "length": num_steps,
                    "control_hz": float(control_hz),
                    "measured_hz": float(episode.measured_hz),
                    "gripper_action_unit": "symmetric_open",
                    "success": bool(success),
                },
                ensure_ascii=False,
            )

            hf.move(_STAGING_GROUP, f"episode_{ep_index:04d}")
        except BaseException:
            if _STAGING_GROUP in hf:
                del hf[_STAGING_GROUP]
            raise

        manifest_doc = json.dumps(candidate_manifest, sort_keys=True)
        hf.attrs["manifest"] = manifest_doc
        if "meta" not in hf:
            hf.create_group("meta")
        hf["meta"].attrs["manifest"] = manifest_doc
        hf.flush()
    return ep_index


def _write_aligned_sensors(
    group: Any,
    episode: RealEpisodeBuffer,
    timestamps: np.ndarray,
) -> None:
    """Write `observation.sensors/<key>/{values,timing,pose}` with full `T` length & binary validity."""
    num_steps = len(timestamps)
    sensors_root = group.create_group("observation.sensors")
    identity_pose = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    for key, step_map in sorted(episode.sensor_steps.items()):
        if not step_map:
            continue
        proto_val, _ = next(iter(step_map.values()))
        val_shape = proto_val.shape
        val_dtype = proto_val.dtype
        values = np.zeros((num_steps, *val_shape), dtype=val_dtype)
        timing = np.zeros((num_steps, 4), dtype=np.float64)
        pose = np.tile(identity_pose, (num_steps, 1))
        pose_map = episode.sensor_poses.get(key, {})

        for t_idx in range(num_steps):
            dec_t = float(timestamps[t_idx])
            if t_idx in pose_map:
                pose[t_idx] = pose_map[t_idx]
            if t_idx in step_map:
                arr, acq_t = step_map[t_idx]
                acq_clamped = min(dec_t, max(0.0, float(acq_t)))
                values[t_idx] = arr
                timing[t_idx] = [acq_clamped, acq_clamped, dec_t, 1.0]
            else:
                timing[t_idx] = [dec_t, dec_t, dec_t, 0.0]

        g_name, _, src_name = key.partition(":")
        s_grp = sensors_root.create_group(key)
        s_grp.attrs["spec"] = json.dumps(
            {
                "group": g_name,
                "source": src_name,
                "dtype": str(values.dtype),
                "shape": [int(s) for s in val_shape],
            },
            sort_keys=True,
        )
        s_grp.create_dataset("values", data=values, compression="gzip", compression_opts=1)
        s_grp.create_dataset("timing", data=timing)
        s_grp.create_dataset("pose", data=pose)


def _existing_episode_indices(hf: Any) -> list[int]:
    indices: list[int] = []
    for key in hf.keys():
        if key.startswith("episode_"):
            suffix = key.rsplit("_", 1)[1]
            if suffix.isdigit():
                indices.append(int(suffix))
    return sorted(indices)


def _validate_compatible_manifest(existing: dict[str, Any], candidate: dict[str, Any]) -> None:
    checks = (
        ("space", existing.get("space"), candidate.get("space")),
        ("representation", existing.get("representation"), candidate.get("representation")),
        ("state.dimension", existing.get("state", {}).get("dimension"), candidate.get("state", {}).get("dimension")),
        ("action.dimension", existing.get("action", {}).get("dimension"), candidate.get("action", {}).get("dimension")),
        ("robot.name", existing.get("robot", {}).get("name"), candidate.get("robot", {}).get("name")),
    )
    for label, old_val, new_val in checks:
        if old_val != new_val:
            raise ValueError(
                f"Refusing to append incompatible episode to existing HDF5 archive: "
                f"archive has {label}={old_val!r}, new episode has {new_val!r}"
            )
    # Preserve union of task names across multi-task archives
    merged_tasks = list(dict.fromkeys([*(existing.get("tasks") or ()), *(candidate.get("tasks") or ())]))
    candidate["tasks"] = merged_tasks


def _build_real_manifest(
    *,
    task_id: str,
    robot_name: str,
    tactile_type: str,
    state_dim: int,
    action_dim: int,
    num_episodes: int,
    fps: float,
    action_space: str,
    joint_count: int = 7,
) -> dict[str, Any]:
    kind = tactile_type.lower().strip()
    full_robot = robot_name if (kind == "none" or robot_name.endswith(f"_{kind}")) else f"{robot_name}_{kind}"
    if action_space == "ee":
        if state_dim != 8 or action_dim != 8:
            raise ValueError(f"action_space='ee' requires 8D state and 8D action; got {state_dim}D / {action_dim}D")
        state_blocks = [
            {
                "name": "policy.ee_position",
                "kind": "position",
                "channels": ["policy.ee_position.x", "policy.ee_position.y", "policy.ee_position.z"],
                "offset": 0,
                "width": 3,
            },
            {
                "name": "policy.ee_rotation",
                "kind": "rotation",
                "channels": [
                    "policy.ee_rotation.x",
                    "policy.ee_rotation.y",
                    "policy.ee_rotation.z",
                    "policy.ee_rotation.w",
                ],
                "offset": 3,
                "width": 4,
            },
            {
                "name": "policy.gripper",
                "kind": "position",
                "channels": ["policy.gripper"],
                "offset": 7,
                "width": 1,
            },
        ]
        action_blocks = [
            {
                "name": "arm.ee_position",
                "kind": "position",
                "channels": ["arm.ee_position.x", "arm.ee_position.y", "arm.ee_position.z"],
                "offset": 0,
                "width": 3,
            },
            {
                "name": "arm.ee_rotation",
                "kind": "rotation",
                "channels": [
                    "arm.ee_rotation.x",
                    "arm.ee_rotation.y",
                    "arm.ee_rotation.z",
                    "arm.ee_rotation.w",
                ],
                "offset": 3,
                "width": 4,
            },
            {
                "name": "arm.gripper",
                "kind": "command",
                "channels": ["arm.gripper"],
                "offset": 7,
                "width": 1,
            },
        ]
    else:
        if state_dim != joint_count + 1 or action_dim != joint_count + 1:
            raise ValueError(
                f"action_space='joint' requires {joint_count + 1}D state and action; "
                f"got {state_dim}D / {action_dim}D"
            )
        state_blocks = [
            {
                "name": "policy.joints",
                "kind": "position",
                "channels": [f"policy.joint_{i}" for i in range(joint_count)],
                "offset": 0,
                "width": joint_count,
            },
            {
                "name": "policy.gripper",
                "kind": "position",
                "channels": ["policy.gripper"],
                "offset": joint_count,
                "width": 1,
            },
        ]
        action_blocks = [
            {
                "name": "arm.joints",
                "kind": "position",
                "channels": [f"arm.joint_{i}" for i in range(joint_count)],
                "offset": 0,
                "width": joint_count,
            },
            {
                "name": "arm.gripper",
                "kind": "command",
                "channels": ["arm.gripper"],
                "offset": joint_count,
                "width": 1,
            },
        ]

    return {
        "robot": {
            "name": full_robot,
            "arms": [
                {
                    "name": "arm",
                    "joint_names": [f"joint_{i}" for i in range(joint_count)],
                    "gripper_joint_names": ["finger_left", "finger_right"],
                    "gripper_command_names": ["gripper"],
                    "ee_body": "fr3_link8",
                }
            ],
        },
        "space": action_space,
        "representation": "absolute",
        "chunk_size": 20,
        "fps": float(fps),
        "num_episodes": int(num_episodes),
        "tasks": [task_id],
        "reconstruction": {},
        "source": {
            "task_id": task_id,
            "robot": full_robot,
            "groups": ["policy"],
            "gripper_action_unit": "symmetric_open",
        },
        "state": {
            "blocks": state_blocks,
            "dimension": state_dim,
        },
        "action": {
            "blocks": action_blocks,
            "dimension": action_dim,
        },
    }
