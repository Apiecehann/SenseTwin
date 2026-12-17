"""Datasets and reports exported by multimodal collection."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from scripts.collect_setup import CollectionSetup
from scripts.collect_wave import CollectionSession
from scripts.video_export import write_mp4
from sensetwin.sensors.config_snapshot import sensor_config_snapshot


def export_dataset(
    setup: CollectionSetup,
    session: CollectionSession,
) -> tuple[Path, str]:
    """Writes the collected HDF5 and optional Zarr datasets."""
    from sensetwin.learning.export import (
        ActionRepresentation,
        ActionSpace,
        build_dataset,
        write_dataset,
    )
    from sensetwin.learning.export.writers.hdf5 import HDF5Writer

    dataset = _dataset(setup, session)
    compression = _compression(setup)
    hdf5_path = HDF5Writer().write(
        dataset,
        setup.paths.dataset,
        image_compression=compression,
    )
    _print_hdf5(hdf5_path, len(session.collected_episodes), compression)
    if setup.args.no_zarr:
        return hdf5_path, ""
    zarr_path = write_dataset(
        dataset,
        setup.paths.dataset / "zarr",
        "zarr",
    )
    print(
        "[sensetwin.collect] Exported Zarr "
        f"({len(session.collected_episodes)} eps) -> {zarr_path}",
        flush=True,
    )
    return hdf5_path, zarr_path


def export_video(
    setup: CollectionSetup,
    session: CollectionSession,
) -> Path:
    """Writes the silent episode-0 rollout."""
    output = setup.paths.root / "video_silent.mp4"
    write_mp4(session.ep0_scene_frames, output, fps=setup.fps)
    return output


def write_summary(
    setup: CollectionSetup,
    session: CollectionSession,
    paths: tuple[Path, str],
    geometry: dict[str, Any],
    tactile: dict[str, Any],
    audio: dict[str, Any],
    silent_video: Path,
) -> dict[str, Any]:
    """Writes the public collection summary."""
    summary = _summary_payload(
        setup,
        session,
        paths,
        geometry,
        tactile,
        audio,
        silent_video,
    )
    output = setup.paths.root / "summary.json"
    output.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    _print_summary(summary, output)
    return summary


def _compression(setup: CollectionSetup) -> str | None:
    value = str(setup.args.hdf5_compression).lower()
    return None if value == "none" else value


def _dataset(
    setup: CollectionSetup,
    session: CollectionSession,
) -> Any:
    from sensetwin.learning.export import (
        ActionRepresentation,
        ActionSpace,
        build_dataset,
    )

    base = build_dataset(
        session.collected_episodes,
        setup.ep_recorder.robot,
        ActionSpace.JOINT,
        ActionRepresentation.ABSOLUTE,
        chunk_size=20,
        source=_dataset_source(setup),
    )
    rows = tuple(
        replace(
            row,
            video=session.ep_video_records[index],
            sensed=session.ep_sensed_records[index],
        )
        for index, row in enumerate(base.rows)
    )
    return replace(base, rows=rows)


def _dataset_source(setup: CollectionSetup) -> dict[str, Any]:
    return {
        "task_id": str(setup.args.task),
        "spec_hash": setup.spec_hash,
        "scenery": str(setup.args.scenery),
        "robot": str(setup.args.robot),
        "renderer": str(setup.args.renderer),
        "groups": list(setup.state_groups),
        "sensor_config": sensor_config_snapshot(setup.cfg.sensors),
    }


def _print_hdf5(
    path: Path,
    episodes: int,
    compression: str | None,
) -> None:
    size_mb = path.stat().st_size / (1024 * 1024)
    print(
        f"[sensetwin.collect] Exported HDF5 ({episodes} eps, "
        f"comp={compression}) -> {path} ({size_mb:.2f} MB)",
        flush=True,
    )


def _summary_payload(
    setup: CollectionSetup,
    session: CollectionSession,
    paths: tuple[Path, str],
    geometry: dict[str, Any],
    tactile: dict[str, Any],
    audio: dict[str, Any],
    silent_video: Path,
) -> dict[str, Any]:
    episodes = session.collected_episodes
    successes = sum(1 for episode in episodes if episode.success)
    partial = len(episodes) < setup.target_eps
    return {
        "status": "partial" if partial else "complete",
        "partial": partial,
        "task": str(setup.args.task),
        "spec_hash": setup.spec_hash,
        "scenery": str(setup.args.scenery),
        "robot": str(setup.args.robot),
        "renderer": str(setup.args.renderer),
        "depth_profile": str(setup.args.depth_profile),
        "episodes_requested": setup.target_eps,
        "episodes_attempted": session.attempted_episodes,
        "episodes_collected": len(episodes),
        "episodes_succeeded": successes,
        "seed_policy": "start_seed + trial_index",
        "trials": setup.trial_plan.summary(),
        "episode_outcomes": session.episode_outcomes,
        "total_frames": int(sum(episode.length for episode in episodes)),
        "episode_0_steps": len(session.ep0_scene_frames),
        "episode_0_success": bool(session.ep0_success),
        "fps": setup.fps,
        "sensed_keys": (
            sorted(session.ep_sensed_records[0])
            if session.ep_sensed_records
            else []
        ),
        "hdf5_path": str(paths[0]),
        "zarr_path": str(paths[1]),
        "video_silent": str(silent_video),
        "geometry_3d": geometry,
        "tactile": tactile,
        "audio": audio,
        "controller_diagnostics": _controller_diagnostics(setup.controller),
        "elapsed_s": round(time.monotonic() - setup.started_at, 2),
    }


def _controller_diagnostics(controller):
    summary = getattr(controller, "diagnostic_summary", None)
    return summary() if callable(summary) else {}


def _print_summary(summary: dict[str, Any], output: Path) -> None:
    tag = "PARTIAL" if summary["partial"] else "DONE"
    print(
        f"[sensetwin.collect] {tag} in {summary['elapsed_s']}s | "
        f"collected={summary['episodes_collected']}"
        f"/{summary['episodes_requested']} "
        f"(attempted={summary['episodes_attempted']}, "
        f"succeeded={summary['episodes_succeeded']}, "
        f"frames={summary['total_frames']}) -> {output}",
        flush=True,
    )
