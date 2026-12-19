"""Command-line contract for the multimodal collection entry point."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.lab_audio_args import add_lab_audio_args

SINGLE_ENV_SONIC_TASKS: frozenset[str] = frozenset(
    {
        "SenseTwin-Sonic-Tap-v0",
        "SenseTwin-Sonic-Collide-v0",
        "SenseTwin-Sonic-Wipe-v0",
        "SenseTwin-Sonic-SheetRub-v0",
        "SenseTwin-Sonic-SheetFold-v0",
        "SenseTwin-Sonic-SheetCrumple-v0",
        "SenseTwin-Sonic-SheetDrag-v0",
        "SenseTwin-Sonic-SoftCompress-v0",
        "SenseTwin-Sonic-SoftStretch-v0",
        "SenseTwin-Sonic-SoftTwist-v0",
        "SenseTwin-Sonic-Latch-v0",
        "SenseTwin-Sonic-Peel-v0",
        "SenseTwin-Sonic-Tear-v0",
        "SenseTwin-Sonic-Pour-v0",
        "SenseTwin-Sonic-Fill-v0",
        "SenseTwin-Sonic-Stir-v0",
        "SenseTwin-Sonic-Slosh-v0",
        "SenseTwin-Sonic-Shake-v0",
        "SenseTwin-Sonic-GranularPour-v0",
    }
)

_TASK_EXPERT_DEFAULTS: dict[str, tuple[str, int]] = {
    "SenseTwin-PegInsert-v0": ("peg_scripted", 1350),
    "SenseTwin-DrawerCycle-v0": ("drawer_scripted", 450),
    "SenseTwin-HingeDoor-v0": ("audio_hinge", 450),
    "SenseTwin-PushBlock-v0": ("push_scripted", 360),
    "SenseTwin-SpringButton-v0": ("button_scripted", 360),
    "SenseTwin-ThreadCycle-v0": ("thread_scripted", 600),
    "SenseTwin-Bulb-v0": ("bulb_scripted", 600),
    "SenseTwin-EggCarton-v0": ("eggs_scripted", 600),
    "SenseTwin-SliceFruit-v0": ("fruit_scripted", 450),
    "SenseTwin-IkeaTable-v0": ("ikea_scripted", 600),
    "SenseTwin-HangMug-v0": ("daily_manipulation", 600),
    "SenseTwin-ObstaclePickPlace-v0": (
        "daily_manipulation",
        600,
    ),
    "SenseTwin-ClothFold-v0": ("daily_cloth", 600),
    "SenseTwin-Sonic-Collide-v0": ("audio_collide", 540),
}


def build_parser() -> argparse.ArgumentParser:
    """Builds the public collector command-line parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Run any SenseTwin task on Lab-Real2Sim with full "
            "multimodal sensing and export."
        )
    )
    _add_task_arguments(parser)
    _add_sensor_arguments(parser)
    _add_export_arguments(parser)
    _add_audio_arguments(parser)
    return parser


def resolve_controller_and_horizon(
    task_id: str,
    requested_control: str,
    requested_steps: int | None,
) -> tuple[str, int]:
    """Resolves a task expert and horizon without changing CLI rules."""
    from sensetwin.envs.registry import family_of, resolve_task_id

    canonical = resolve_task_id(task_id)
    expert, default_steps = _task_defaults(
        canonical,
        family_of(canonical),
    )
    control = expert if requested_control == "auto" else requested_control
    if requested_steps is not None:
        return control, int(requested_steps)
    return control, _horizon(canonical, control, default_steps)


def _horizon(task: str, control: str, default: int) -> int:
    if task == "SenseTwin-Sonic-Collide-v0" and control != "audio_collide":
        return 300
    return default


def audio_renderer(args: argparse.Namespace) -> str:
    """Resolve automatic selection after task canonicalization."""
    return getattr(args, "audio_renderer", None) or "auto"


def validate_audio_renderer(args, canonical):
    renderer = audio_renderer(args)
    if renderer not in ("pbr", "auto"):
        raise ValueError("contact audio requires PBR")
    explicit = renderer == "pbr" or getattr(args, "dub_audio", False)
    _select_audio(args, canonical, explicit)


def _select_audio(args, canonical, explicit):
    requested = explicit or getattr(args, "substep_forces", False)
    if requested:
        _validate_pbr_collection(args, canonical)
    supported = canonical == "SenseTwin-Sonic-Collide-v0"
    args.no_audio = getattr(args, "no_audio", False) or not supported
    args.audio_renderer = "off" if args.no_audio else "pbr"


def _validate_pbr_collection(
    args: argparse.Namespace,
    canonical: str,
) -> None:
    if canonical != "SenseTwin-Sonic-Collide-v0":
        raise ValueError(
            "--audio-renderer pbr requires task SenseTwin-Sonic-Collide-v0"
        )
    if getattr(args, "no_audio", False):
        raise ValueError(
            "--audio-renderer pbr cannot be combined with --no-audio"
        )


def _task_defaults(
    canonical: str,
    family: str,
) -> tuple[str, int]:
    if canonical in _TASK_EXPERT_DEFAULTS:
        return _TASK_EXPERT_DEFAULTS[canonical]
    if family.startswith("audio_"):
        return family, 360
    return "scripted", 360


def _add_task_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--list-tasks",
        action="store_true",
        help="List registered SenseTwin task IDs and exit.",
    )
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
        help="Scenery name (default: lab-real2sim).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/lab_real2sim_run"),
        help="Output directory.",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=1,
        help="Parallel GPU environments per wave.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=1,
        help="Target number of recorded episodes.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Maximum control steps per wave.",
    )
    parser.add_argument(
        "--only-success",
        action="store_true",
        help="Keep only succeeded episodes.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed.",
    )
    from sensetwin.envs.controllers import CONTROLLERS

    parser.add_argument(
        "--controller",
        default="auto",
        choices=("auto", *CONTROLLERS),
        help="Action controller ('auto' selects the task expert).",
    )


def _add_sensor_arguments(parser: argparse.ArgumentParser) -> None:
    from sensetwin.sensors.presets import add_lab_sensor_args

    add_lab_sensor_args(
        parser,
        default_width=400,
        default_height=300,
        include_toggles=True,
    )


def _add_audio_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--substep-forces",
        action="store_true",
        help="Record measured pair-substep forces in contact_substeps.npz.",
    )
    parser.add_argument(
        "--substep-force-capacity",
        type=int,
        default=262144,
        help="Maximum occupied pair-substep rows per control-step drain.",
    )
    parser.add_argument(
        "--dub-audio",
        action="store_true",
        help="Run WorldSonus dubbing on episode 0.",
    )
    add_lab_audio_args(parser)


def _add_export_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--no-pointcloud",
        action="store_true",
        help="Skip point-cloud capture and geometry exports.",
    )
    parser.add_argument(
        "--fps-points",
        type=int,
        default=1024,
        help="Fixed point count for FPS export.",
    )
    parser.add_argument(
        "--voxel-size-mm",
        type=float,
        default=10.0,
        help="Primary voxel size in millimetres.",
    )
    parser.add_argument(
        "--voxel-fine-mm",
        type=float,
        default=8.0,
        help="Fine voxel size in millimetres.",
    )
    parser.add_argument(
        "--export-dense-voxel-h5",
        action="store_true",
        help="Embed dense voxels in tabular exports.",
    )
    parser.add_argument(
        "--export-per-view-pc",
        action="store_true",
        help="Export per-view point-cloud streams.",
    )
    parser.add_argument(
        "--skip-depth-h5",
        action="store_true",
        help="Omit raw depth maps from tabular exports.",
    )
    parser.add_argument(
        "--save-3d-video",
        action="store_true",
        help="Render an episode-0 3D rollout video.",
    )
    parser.add_argument(
        "--video-3d-stride",
        type=int,
        default=2,
        help="Step stride for the 3D rollout video.",
    )
    parser.add_argument(
        "--hdf5-compression",
        default="lzf",
        choices=("lzf", "none"),
        help="Lossless HDF5 image compression.",
    )
    parser.add_argument(
        "--no-zarr",
        action="store_true",
        help="Skip the duplicate Zarr export.",
    )
