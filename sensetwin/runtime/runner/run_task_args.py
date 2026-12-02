"""The command line of the run-task entry point."""

from __future__ import annotations

import argparse
from typing import Any

from sensetwin.runtime.runner.run_task_parser_core import (
    add_export_a_arguments,
    add_export_b_arguments,
    add_run_arguments,
    add_task_arguments,
)
from sensetwin.runtime.runner.run_task_parser_io import (
    add_camera_arguments,
    add_output_arguments,
)
from sensetwin.runtime.runner.run_task_resolution import (
    read_checkpoint,
    read_task_sheet,
    resolve_arguments,
)
from sensetwin.paths import CONFIGS_DIR

PRIMARY_TASK = "SenseTwin-MoveCup-v0"
DEFAULT_TASK_CONFIG = CONFIGS_DIR / "tasks/move_cup_factory.yaml"


def parser(description: str) -> argparse.ArgumentParser:
    """Build the complete run-task argument parser."""
    made = argparse.ArgumentParser(
        prog="python scripts/run_task.py",
        description=description,
    )
    add_task_arguments(made)
    add_run_arguments(made)
    add_export_a_arguments(made)
    add_export_b_arguments(made)
    add_camera_arguments(made)
    add_output_arguments(made)
    return made


__all__ = [
    "DEFAULT_TASK_CONFIG",
    "PRIMARY_TASK",
    "parser",
    "read_checkpoint",
    "read_task_sheet",
    "resolve_arguments",
]
