"""The shared Lab-Real2Sim sensor CLI options.

Collection and evaluation both register these options, so their names,
defaults, and choices are stated once here rather than in each script.
"""

from __future__ import annotations

import argparse

DEPTH_PROFILE_CHOICES: tuple[str, ...] = (
    "clean",
    "realsense",
    "realsense_completed",
    "d435",
    "d435_completed",
    "d455",
    "d455_completed",
    "d405",
    "d405_completed",
)


def _add_camera_args(
    parser: argparse.ArgumentParser,
    default_width: int,
    default_height: int,
) -> None:
    parser.add_argument(
        "--renderer",
        type=str,
        default="ovrtx",
        choices=["ovrtx", "newton_warp"],
        help="Camera backend.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=int(default_width),
        help="Camera width [px].",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=int(default_height),
        help="Camera height [px].",
    )
    parser.add_argument(
        "--no-wrist",
        action="store_true",
        help="Disable wrist RealSense D405 camera.",
    )
    parser.add_argument(
        "--no-second-scene",
        action="store_true",
        help="Disable secondary side tripod RealSense camera.",
    )


def _add_tactile_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--tactile-width",
        type=int,
        default=160,
        help=(
            "Tactile width [px] (default: 160 for GelSight Mini; "
            "auto 120x210 for XenseWS if left at 160x120)."
        ),
    )
    parser.add_argument(
        "--tactile-height",
        type=int,
        default=120,
        help=(
            "Tactile height [px] (default: 120 for GelSight Mini; "
            "auto 120x210 for XenseWS if left at 160x120)."
        ),
    )
    parser.add_argument(
        "--depth-profile",
        type=str,
        default="clean",
        choices=DEPTH_PROFILE_CHOICES,
        help=(
            "Depth physical profile: 'clean' (GT metric), "
            "'realsense' (raw D435i+D405 stereo), or "
            "'realsense_completed'."
        ),
    )


def _add_toggle_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--no-tactile",
        action="store_true",
        help="Disable dual optical tactile sensors.",
    )
    parser.add_argument(
        "--no-audio",
        action="store_true",
        help=(
            "Disable causal audio sensor & WorldSonus "
            "contact driver."
        ),
    )


def add_lab_sensor_args(
    parser: argparse.ArgumentParser,
    *,
    default_width: int = 400,
    default_height: int = 300,
    include_toggles: bool = False,
) -> argparse.ArgumentParser:
    """Register shared camera, depth, and tactile CLI options."""
    _add_camera_args(parser, default_width, default_height)
    _add_tactile_args(parser)
    if include_toggles:
        _add_toggle_args(parser)
    return parser
