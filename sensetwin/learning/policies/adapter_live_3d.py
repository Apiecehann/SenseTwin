"""Point-cloud and voxel inputs for the model controller."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


class _Live3DMixin:
    """Captures live 3D sensor groups on demand."""

    def _decode_live_3d(
        self,
        env: Any,
        name: str,
        live_cache: dict[str, dict],
    ) -> torch.Tensor:
        captures = live_cache.get("_pointcloud_captures")
        if captures is None:
            captures = self._capture_live_3d(env, live_cache)
            live_cache["_pointcloud_captures"] = captures
        values = (
            self._stack_points(captures)
            if name == "pointcloud_fused"
            else self._stack_voxels(captures)
        )
        return values.to(self._target_device(env))

    @staticmethod
    def _stack_points(captures: tuple[Any, ...]) -> torch.Tensor:
        points = [item.points for item in captures]
        if not _all_present(points):
            raise ValueError("point-cloud capture returned no points")
        return torch.from_numpy(
            np.ascontiguousarray(np.stack(points, axis=0)[:, None])
        )

    @staticmethod
    def _stack_voxels(captures: tuple[Any, ...]) -> torch.Tensor:
        volumes = [item.voxel_volume for item in captures]
        if not _all_present(volumes):
            raise ValueError("voxel capture returned no grids")
        return torch.from_numpy(
            np.ascontiguousarray(np.stack(volumes, axis=0)[:, None])
        )

    def _capture_live_3d(
        self,
        env: Any,
        sensed: dict[str, dict],
    ) -> tuple[Any, ...]:
        from sensetwin.envs.pointcloud_capture import capture_pointclouds
        from sensetwin.sensors.geometry.geometry_3d import (
            DEFAULT_WORKSPACE_BOUNDS,
        )

        return capture_pointclouds(
            env,
            tuple(range(int(env.num_envs))),
            sensed=sensed,
            num_points=self._point_count(),
            voxel_size_m=self._voxel_size(),
            bounds=DEFAULT_WORKSPACE_BOUNDS,
        )

    def _point_count(self) -> int | None:
        if "pointcloud_fused" not in self.sensor_groups:
            return None
        entries = self.model.sensors.inputs("pointcloud_fused")
        return (
            int(entries[0].option_map().get("num_points", 512))
            if entries
            else 512
        )

    def _voxel_size(self) -> float | None:
        if "voxels" not in self.sensor_groups:
            return None
        entries = self.model.sensors.inputs("voxels")
        return (
            float(
                entries[0].option_map().get(
                    "voxel_size_m",
                    0.010,
                )
            )
            if entries
            else 0.010
        )


def _all_present(values: list[Any]) -> bool:
    for value in values:
        if value is None:
            return False
    return True
