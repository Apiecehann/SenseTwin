"""Model-facing observation and action surfaces for Bench environments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch

from sensetwin.envs.spec import ActionSpec, ObservationGroup, ObservationKind
from sensetwin.envs.spec import ObservationSpec, TaskSpec
from sensetwin.sensors.vision.camera import (
    camera_entity_name,
    frame_buffer,
    pre_render_ovrtx_cameras,
)


@dataclass(frozen=True, slots=True)
class BenchmarkActionManager:
    """The batch action width exposed to controllers."""

    total_action_dim: int


class BenchmarkObservationManager:
    """Computes Bench state and camera groups in batch order."""

    def __init__(self, env: Any, state_dim: int) -> None:
        self.env = env
        views = tuple(env.cfg.sensors.observe)
        dims = _camera_dims(env, views)
        image_dim = (
            sum(height * width * 3 for height, width in dims)
            if views
            else 0
        )
        self.group_obs_dim = {"policy": int(state_dim)}
        if views:
            self.group_obs_dim["camera"] = image_dim
        self.active_terms = {
            "policy": ("state",),
            "camera": views,
        }
        self.group_obs_term_dim = {
            "policy": ((int(state_dim),),),
            "camera": tuple((h, w, 3) for h, w in dims),
        }
        self.group_obs_concatenate = {"policy": True, "camera": True}

    def compute_group(self, name: str) -> torch.Tensor:
        if name == "policy":
            return self.env.read_state()
        if name == "camera":
            return self.env.read_cameras()
        raise ValueError(f"unknown Bench observation group {name!r}")


def benchmark_spec(
    task: Any,
    cfg: Any,
    *,
    state_dim: int,
    action_dim: int,
) -> TaskSpec:
    groups = _observation_groups(task, cfg, state_dim)
    return TaskSpec(
        task_id=task.task_id,
        version="1.0.0",
        workflow="direct",
        description=task.title_en,
        tags=("sim2real_bench", task.modality),
        observations=ObservationSpec(groups=tuple(groups)),
        action=_action_spec(task, action_dim),
        metadata={
            "robot_mode": task.robot_mode,
            "duration_s": float(task.duration_s),
        },
    )


def _observation_groups(
    task: Any,
    cfg: Any,
    state_dim: int,
) -> list[ObservationGroup]:
    groups = [
        ObservationGroup(
            name="policy",
            dim=int(state_dim),
            terms=("state",),
            metadata={"source": task.task_id},
        )
    ]
    views = tuple(cfg.sensors.observe)
    if views:
        groups.append(_camera_group(cfg, views))
    return groups


def _action_spec(task: Any, action_dim: int) -> ActionSpec:
    if task.robot_mode == "aloha_bimanual":
        return ActionSpec(dim=int(action_dim), arm_dim=6, gripper_dim=2)
    return ActionSpec(dim=int(action_dim), arm_dim=7, gripper_dim=1)


def _camera_group(
    cfg: Any,
    views: tuple[str, ...],
) -> ObservationGroup:
    dims = _camera_dims(cfg, views)
    return ObservationGroup(
        name="camera",
        kind=ObservationKind.RGB,
        dim=len(views) * dims[0][0] * dims[0][1] * 3,
        terms=views,
        requires=("camera.rgb",),
        image_shape=dims[0],
        metadata={"channels": 3, "source_sensors": list(views)},
    )


def _camera_dims(
    cfg_or_env: Any,
    views: Sequence[str],
) -> tuple[tuple[int, int], ...]:
    cfg = getattr(cfg_or_env, "cfg", cfg_or_env)
    mounts = {mount.name: mount for mount in cfg.sensors.resolved_mounts()}
    return tuple(
        (int(mounts[view].height), int(mounts[view].width))
        for view in views
    )


def read_cameras(env: Any) -> torch.Tensor:
    views = tuple(env.cfg.sensors.observe)
    if not views:
        raise ValueError("this Bench environment observes no camera")
    _render_views(env, views)
    frames = []
    for view in views:
        sensor = env.scene[camera_entity_name(view)]
        frame = frame_buffer(sensor).torch
        frames.append(frame)
    return _normalized_rgb(frames).reshape(env.num_envs, -1)


def _normalized_rgb(frames: list[torch.Tensor]) -> torch.Tensor:
    batch = frames[0] if len(frames) == 1 else torch.stack(frames, dim=1)
    batch = batch.to(torch.float32, copy=True)
    return batch.div_(255.0)


def _render_views(env: Any, views: tuple[str, ...]) -> None:
    if len(views) >= 2:
        pre_render_ovrtx_cameras(env, views)
