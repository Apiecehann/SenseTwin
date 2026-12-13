#!/usr/bin/env python3
"""Evaluate trained multimodal policies on Lab-Real2Sim."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from scripts._cuda_env import ensure_venv_cuda_ld_path

ensure_venv_cuda_ld_path()

_TOOLS_DIR = str(Path(__file__).resolve().parent)
sys.path[:] = [path for path in sys.path if path != _TOOLS_DIR]
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from scripts.eval_args import build_parser
from scripts.eval_artifacts import (
    render_rollout,
    write_evaluation_summary,
)
from scripts.eval_rollout import evaluate_rollouts
from scripts.eval_setup import prepare_evaluation

_build_parser = build_parser


def evaluate_checkpoint(
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Runs one checkpoint evaluation and writes its report."""
    started_at = time.monotonic()
    setup = prepare_evaluation(args)
    try:
        run = evaluate_rollouts(setup)
    finally:
        _close_setup(setup)
    render_rollout(setup, run)
    return write_evaluation_summary(setup, run, started_at)


def _close_setup(setup: Any) -> None:
    close = getattr(setup.model, "close", None)
    try:
        if callable(close):
            close()
    finally:
        setup.env.close()


def main(argv: list[str] | None = None) -> int:
    """Runs evaluation and reports invalid arguments through argparse."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        evaluate_checkpoint(args)
    except ValueError as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
