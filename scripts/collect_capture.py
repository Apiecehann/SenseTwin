"""Capture adapters for one collection wave."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class _Capture:
    sensed: dict[str, Any]
    forces: np.ndarray
    forces_n: np.ndarray
    now: float


class CaptureMixin:
    def capture(self, step: int) -> _Capture:
        """Reads one pre-step snapshot and updates the mode buffers."""
        from sensetwin.envs.sensed import (
            jaw_forces_6d,
            read_sensed,
            simulation_time,
        )

        now = simulation_time(self.session.env)
        self.session.ep_recorder.before_step(self.session.env)
        sensed = read_sensed(
            self.session.env,
            self.session.specs,
            return_deformed=False,
        )
        forces = jaw_forces_6d(self.session.env)
        forces_n = (
            np.linalg.norm(forces[:, 0:3], axis=-1)
            + np.linalg.norm(forces[:, 3:6], axis=-1)
        ).astype(np.float32)
        capture = _Capture(sensed, forces, forces_n, now)
        self._buffer_sensors(capture)
        self._capture_clouds(capture, step)
        return capture

    def _buffer_sensors(self, capture: _Capture) -> None:
        time_row = np.array(
            [capture.now, capture.now, capture.now, 1.0],
            dtype=np.float64,
        )
        pose_row = np.array(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            dtype=np.float32,
        )
        for env in self._active_envs():
            for key, sample in capture.sensed.items():
                if self.session.specs[key]["storage"] != "scalar":
                    continue
                for field_name in ("values", "timing", "pose"):
                    self.sensed_buf[env][key][field_name].append(
                        sample[field_name][env].copy()
                    )
            for key, spec in self.session.specs.items():
                if spec["storage"] != "frame":
                    continue
                sample = capture.sensed[key]
                self.cam_buf[env][spec["source"]].append(
                    sample["values"][env].copy()
                )
                self.frame_timing_buf[env][key].append(
                    sample["timing"][env].copy()
                )
                self.frame_pose_buf[env][key].append(
                    sample["pose"][env].copy()
                )
            self.force_buf[env].append(capture.forces[env].copy())
            self.force_t[env].append(time_row.copy())
            self.force_p[env].append(pose_row.copy())

    def _capture_clouds(self, capture: _Capture, step: int) -> None:
        if self.session.args.no_pointcloud:
            return
        from sensetwin.envs.pointcloud_capture import capture_pointclouds
        from sensetwin.sensors.geometry.geometry_3d import (
            DEFAULT_WORKSPACE_BOUNDS,
            voxelize_pointcloud,
        )

        active = self._active_envs()
        voxel_size, retain_dense = self._cloud_options(active)
        captures = capture_pointclouds(
            self.session.env,
            active,
            sensed=capture.sensed,
            num_points=int(self.session.args.fps_points),
            voxel_size_m=voxel_size,
            bounds=DEFAULT_WORKSPACE_BOUNDS,
            retain_dense=retain_dense,
        )
        for item in captures:
            self._store_cloud(item, capture, step, voxelize_pointcloud)

    def _cloud_options(
        self,
        active: list[int],
    ) -> tuple[float | None, tuple[int, ...]]:
        voxel_size = (
            float(self.session.args.voxel_size_mm) * 1e-3
            if self.session.args.export_dense_voxel_h5
            else None
        )
        retain_dense = (0,) if 0 in active else ()
        return voxel_size, retain_dense

    def _store_cloud(
        self,
        capture_item: Any,
        capture: _Capture,
        step: int,
        voxelize: Any,
    ) -> None:
        if capture_item.points is None:
            raise RuntimeError("point-cloud capture returned no samples")
        env = capture_item.env_index
        self.fps_pc_buf[env].append(capture_item.points)
        self.fps_pc_t[env].append(
            np.array(
                [capture.now, capture.now, capture.now, 1.0],
                dtype=np.float64,
            )
        )
        self.fps_pc_p[env].append(self._env_origin_pose(env))
        self._store_voxel(capture_item, env)
        if self._is_showcase_env(env):
            self._showcase(capture_item, capture, step, voxelize)

    def _store_voxel(self, capture_item: Any, env: int) -> None:
        if capture_item.voxel_volume is None:
            return
        self.vox_buf[env].append(capture_item.voxel_volume)
        self.dense_vox_shape = capture_item.voxel_volume.shape

    def _is_showcase_env(self, env: int) -> bool:
        return self.wave_index == 0 and env == 0

    def _env_origin_pose(self, env: int) -> np.ndarray:
        origin = np.zeros(3, dtype=np.float32)
        scene = self.session.env.scene
        if hasattr(scene, "env_origins"):
            origin = (
                scene.env_origins[env]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )
        return np.array(
            [*origin.tolist(), 0.0, 0.0, 0.0, 1.0],
            dtype=np.float32,
        )

    def _active_envs(self) -> list[int]:
        return [
            env
            for env, active in enumerate(self.active)
            if active
        ]
