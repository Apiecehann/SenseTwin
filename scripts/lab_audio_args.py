"""Shared audio-policy arguments for collection and evaluation."""

from __future__ import annotations

import argparse

__all__ = ["add_lab_audio_args"]


def add_lab_audio_args(parser: argparse.ArgumentParser) -> None:
    """Register the audio settings that can change the task spec."""
    parser.add_argument(
        "--audio-material",
        default="plastic_hard_2",
        help="Clatter/WorldSonus material key.",
    )
    parser.add_argument(
        "--audio-mechanism",
        default="impact",
        help="Clatter/WorldSonus mechanism.",
    )
    parser.add_argument(
        "--audio-renderer",
        choices=("worldsonus", "pbr"),
        default="worldsonus",
        help=(
            "Microphone rendering strategy for audio sensors; independent "
            "of the camera --renderer option."
        ),
    )
    parser.add_argument(
        "--audio-prompt",
        default=(
            "A robotic arm grasps a plastic cube and places it onto "
            "a plate on a matte laboratory workbench."
        ),
        help="Text prompt for WorldSonus audio.",
    )
