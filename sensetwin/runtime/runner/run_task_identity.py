"""The identity and provenance a run records before building a scene."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from typing import Any

import sensetwin.assets as assets
from sensetwin.envs.kit import plant_name
from sensetwin.learning.export import ActionRepresentation, ActionSpace
from sensetwin.runtime.runlog import RunInfo


def assets_report() -> dict:
    """Returns the cache status of every asset set a task may need."""
    root = assets.cache_root()
    return {
        name: {
            "status": assets.available()[name].value,
            "root": str(root / name),
        }
        for name in assets.spec_names()
    }


def run_identity(
    args: argparse.Namespace,
    controller_name: str,
    cfg: Any,
    declared_observe: Sequence[str],
    built_views: Sequence[str],
    keep_frames: bool,
    video_fps: float,
    video_env: int,
    frame_envs: int,
    diagnostics: Sequence[str],
    declared_views: Sequence[str],
    config_file: Any,
    sensor_file: Any,
    task_id: str,
    mode: str,
) -> RunInfo:
    """Builds the run identity from the resolved command-line inputs."""
    extra = _identity_extra(
        args,
        controller_name,
        cfg,
        declared_observe,
        built_views,
        keep_frames,
        video_fps,
        video_env,
        frame_envs,
        diagnostics,
        declared_views,
    )
    _add_file_identity(extra, args, config_file, sensor_file)
    return RunInfo(
        task_id=task_id,
        mode=mode,
        seed=args.seed,
        num_envs=args.num_envs,
        tag=args.tag,
        extra=extra,
    )


def _identity_extra(
    args: argparse.Namespace,
    controller_name: str,
    cfg: Any,
    declared_observe: Sequence[str],
    built_views: Sequence[str],
    keep_frames: bool,
    video_fps: float,
    video_env: int,
    frame_envs: int,
    diagnostics: Sequence[str],
    declared_views: Sequence[str],
) -> dict[str, Any]:
    identity = {
        "controller": controller_name,
        # The plant is not reliably recoverable from demonstration values.
        # Record which arm and gravity model produced this run.
        "plant": plant_name(
            scripted=bool(getattr(cfg, "robot_high_pd", False)),
            gravity_compensated=bool(
                getattr(cfg, "robot_gravity_compensated", False)
            ),
        ),
        "max_steps": args.max_steps,
        "cuda_graph": bool(args.cuda_graph),
        "physics_preset": args.physics_preset,
        "device": args.device,
        "view": args.view,
        # Record the seed range and stopping rule so the trial set can be
        # identified without reconstructing it from finished episodes.
        "trials": {
            "start_seed": args.seed,
            "trials": args.episodes,
            "successes_wanted": args.successes,
        },
        # These cameras enter the MDP, rather than existing only for video.
        "observed_cameras": list(declared_observe),
        # Recording contents determine cost and determine what an operator
        # can inspect later without opening the archive.
        "recording": _recording_identity(
            args,
            built_views,
            keep_frames,
            video_fps,
            video_env,
            frame_envs,
            diagnostics,
        ),
        # Declared, built, and state-only cameras are distinct. A state-only
        # run still records the views a later render must reconstruct.
        "cameras": _camera_identity(
            args,
            declared_observe,
            declared_views,
            built_views,
        ),
    }
    return identity


def _recording_identity(
    args: argparse.Namespace,
    built_views: Sequence[str],
    keep_frames: bool,
    video_fps: float,
    video_env: int,
    frame_envs: int,
    diagnostics: Sequence[str],
) -> dict[str, Any]:
    return {
        "views": list(built_views) if keep_frames else [],
        "frame_encoding": _frame_encoding(args, keep_frames),
        "fps": video_fps,
        "env_index": video_env if keep_frames else None,
        "frame_envs": _recorded_env_count(
            built_views,
            keep_frames,
            frame_envs,
        ),
        "diagnostics": list(diagnostics),
    }


def _frame_encoding(
    args: argparse.Namespace,
    keep_frames: bool,
) -> str | None:
    if not keep_frames:
        return None
    return args.video_encoding


def _recorded_env_count(
    built_views: Sequence[str],
    keep_frames: bool,
    frame_envs: int,
) -> int:
    if keep_frames and built_views:
        return frame_envs
    return 0


def _camera_identity(
    args: argparse.Namespace,
    declared_observe: Sequence[str],
    declared_views: Sequence[str],
    built_views: Sequence[str],
) -> dict[str, Any]:
    return {
        "declared_views": list(declared_views),
        "declared_observe": list(declared_observe),
        "built": bool(built_views),
        "state_only": not bool(args.camera),
    }


def _add_file_identity(
    extra: dict[str, Any],
    args: argparse.Namespace,
    config_file: Any,
    sensor_file: Any,
) -> None:
    _add_checkpoint(extra, args)
    _add_configs(extra, config_file, sensor_file)
    _add_export(extra, args)


def _add_checkpoint(
    extra: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    if not args.checkpoint:
        return
    extra["checkpoint"] = args.checkpoint
    extra["policy_groups"] = (
        args.policy_groups or "the checkpoint's own"
    )


def _add_configs(
    extra: dict[str, Any],
    config_file: Any,
    sensor_file: Any,
) -> None:
    if config_file is not None:
        extra["task_config"] = str(config_file.path)
    if sensor_file is not None:
        extra["sensor_config"] = str(sensor_file.path)


def _add_export(
    extra: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    if not args.export:
        return
    # Keep dataset intent in run.json; readers should not have to inspect
    # the directory tree to discover that exports exist.
    extra["export"] = {
        "formats": sorted(set(args.export)),
        "spaces": args.export_space or [str(ActionSpace.JOINT)],
        "representations": args.export_representation
        or [str(ActionRepresentation.ABSOLUTE)],
        "chunk_size": args.export_chunk,
    }
