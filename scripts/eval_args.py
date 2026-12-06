"""Command-line contract for checkpoint evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.lab_audio_args import add_lab_audio_args


def build_parser() -> argparse.ArgumentParser:
    """Builds the public evaluation command-line parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a trained checkpoint or remote Pi0.5 policy "
            "closed-loop on Lab-Real2Sim."
        )
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--checkpoint",
        type=Path,
        help="Policy checkpoint from scripts/train.py.",
    )
    source.add_argument(
        "--policy-config",
        type=Path,
        help="Remote Pi0.5 policy file, such as pi05_vision.yaml.",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Override the prompt in a Pi0.5 policy file.",
    )
    parser.add_argument(
        "--openpi-host",
        default=None,
        help="Override the OpenPI host in a Pi0.5 policy file.",
    )
    parser.add_argument(
        "--openpi-port",
        type=int,
        default=None,
        help="Override the OpenPI port in a Pi0.5 policy file.",
    )
    _add_scene_arguments(parser)
    _add_rollout_arguments(parser)
    return parser


def _add_scene_arguments(parser: argparse.ArgumentParser) -> None:
    from sensetwin.sensors.presets import add_lab_sensor_args

    parser.add_argument(
        "--task",
        default="SenseTwin-PegInsert-v0",
        help="Registered SenseTwin task ID.",
    )
    parser.add_argument(
        "--robot",
        default="franka_robotiq_gelsight",
        help="Robot profile.",
    )
    parser.add_argument(
        "--scenery",
        default="lab-real2sim",
        help="Scenery name.",
    )
    add_lab_sensor_args(
        parser,
        default_width=400,
        default_height=300,
        include_toggles=True,
    )
    add_lab_audio_args(parser)


def _add_rollout_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--num-envs",
        type=int,
        default=4,
        help="Parallel evaluation environments.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=8,
        help="Total held-out evaluation trials.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=320,
        help="Maximum control steps per rollout.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1000,
        help="Base held-out evaluation seed.",
    )
    parser.add_argument(
        "--chunk-execute-steps",
        type=_positive_int,
        default=None,
        metavar="N",
        help="Actions executed before replanning.",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Inference device (cuda/cpu).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/osl_eval"),
        help="Output directory for metrics and video.",
    )


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value
