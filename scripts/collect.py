#!/usr/bin/env python3
"""Collect multimodal episodes and export training-ready artifacts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

_TOOLS_DIR = str(Path(__file__).resolve().parent)
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:] = [path for path in sys.path if path != _TOOLS_DIR]
sys.path.insert(0, str(REPO_ROOT))

from scripts.collect_args import (
    SINGLE_ENV_SONIC_TASKS,
    build_parser,
)
from scripts.collect_artifacts import (
    export_dataset,
    export_video,
    write_summary,
)
from scripts.collect_audio import export_audio
from scripts.collect_geometry import export_geometry, export_tactile
from scripts.collect_loop import run_collection
from scripts.collect_setup import prepare_collection


def run_multimodal_lab(
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Collects episodes and writes all configured artifacts."""
    setup = prepare_collection(args)
    try:
        session = run_collection(setup)
        if not session.collected_episodes:
            raise RuntimeError(
                "No episodes were collected! Increase --max-steps "
                "or drop --only-success."
            )
        dataset_paths = export_dataset(setup, session)
        geometry = export_geometry(setup, session)
        tactile = export_tactile(setup, session)
        silent_video = export_video(setup, session)
    finally:
        setup.env.close()
    audio = export_audio(setup, session, silent_video)
    return write_summary(
        setup,
        session,
        dataset_paths,
        geometry,
        tactile,
        audio,
        silent_video,
    )


def main(argv: list[str] | None = None) -> int:
    """Runs the collector and maps expected failures to exit codes."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.list_tasks:
        _print_tasks()
        return 0
    try:
        summary = run_multimodal_lab(args)
    except ValueError as error:
        print(
            f"[sensetwin.collect] ERROR: {error}",
            file=sys.stderr,
        )
        return 2
    return _success_exit_code(args, summary)


def _success_exit_code(
    args: argparse.Namespace,
    summary: dict[str, Any],
) -> int:
    if (
        args.only_success
        and summary["episodes_collected"] < int(args.episodes)
    ):
        return 1
    return 0


def _print_tasks() -> None:
    from sensetwin.envs.registry import task_ids

    for task_id in task_ids():
        suffix = (
            "  [max_num_envs=1]"
            if task_id in SINGLE_ENV_SONIC_TASKS
            else ""
        )
        print(f"{task_id}{suffix}")


if __name__ == "__main__":
    raise SystemExit(main())
