"""CLI entry point for 30 Hz physical SpaceMouse teleoperation into `scripts/train.py`-ready HDF5 archives."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_ROOT = str(_Path(__file__).resolve().parents[1])
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)

import argparse
from dataclasses import replace
from pathlib import Path
import sys
import numpy as np

from real_world.aligner import SenseTwinObservationAligner
from real_world.config import load_hardware_config
from real_world.robots import (
    FrankaRealArm,
    MockRGBDCamera,
    MockTactileSensor,
    default_camera_calibrations,
)


class _DryRunTeleop:
    """Deterministic SpaceMouse stub for `--dry-run` pipeline verification."""

    def __init__(self) -> None:
        self._step = 0

    def reset_episode_state(self) -> None:
        self._step = 0

    def read_teleop(self, *, ee_to_base: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, str | None]:
        del ee_to_base
        self._step += 1
        dpos = np.array([0.002, 0.0, 0.0], dtype=np.float32)
        drot = np.array([0.0, 0.01, 0.0], dtype=np.float32)
        evt = "close" if self._step == 3 else None
        return dpos, drot, evt


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="scripts/collect_real.py",
        description="Collect 30 Hz physical SpaceMouse teleoperation episodes into SenseTwin HDF5 format.",
    )
    ap.add_argument(
        "--hardware-config",
        type=Path,
        default=None,
        help="Path to physical station YAML (e.g. `configs/real_world/franka_fr3_fudan.yaml`)",
    )
    ap.add_argument("--task-id", type=str, default="real_franka_teleop", help="Task identifier in HDF5 manifest")
    ap.add_argument("--out", type=Path, required=True, help="Target `.h5` dataset file path")
    ap.add_argument("--episodes", type=int, default=1, help="Number of episodes to record")
    ap.add_argument("--max-steps", type=int, default=150, help="Control steps per episode at `--hz`")
    ap.add_argument(
        "--hz",
        type=float,
        default=None,
        help="Override recording & Deoxys control frequency [Hz] (defaults to station YAML `hz` or 30 Hz)",
    )
    ap.add_argument(
        "--action-space",
        choices=("joint", "ee"),
        default="joint",
        help="Trainable absolute action space (`joint` 8D [q0..q6, grip] or `ee` 8D [x,y,z,qx,qy,qz,qw, grip])",
    )
    ap.add_argument("--tactile", choices=("gelsight", "xense", "none"), default="none")
    ap.add_argument(
        "--mark-success",
        action="store_true",
        help="Explicitly label recorded episodes `success=True` (defaults to `False` until verified)",
    )
    ap.add_argument(
        "--twin26",
        action="store_true",
        help="Enforce Twin26 >=224x224 RGB & optical tactile grid contract",
    )
    ap.add_argument("--dry-run", action="store_true", help="Record synthetic loopback trajectory without hardware")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.episodes < 1 or args.max_steps < 1:
        print("[collect_real] --episodes and --max-steps must be positive", file=sys.stderr)
        return 2
    if args.hz is not None and args.hz <= 0.0:
        print("[collect_real] --hz must be positive", file=sys.stderr)
        return 2
    if not args.dry_run and args.hardware_config is None:
        print(
            "[collect_real] Pass `--hardware-config configs/real_world/franka_fr3_fudan.yaml` "
            "for physical teleoperation, or `--dry-run` for offline schema verification.",
            file=sys.stderr,
        )
        return 2

    from real_world.teleop_collector import RealTeleopCollector, append_episode_to_hdf5

    if args.dry_run:
        eff_hz = float(args.hz) if args.hz is not None else 30.0
        arm = FrankaRealArm(dry_run=True)
        cams = {"scene": MockRGBDCamera(), "wrist": MockRGBDCamera()}
        tactile = (
            {}
            if args.tactile == "none"
            else {"pad_left": MockTactileSensor(args.tactile), "pad_right": MockTactileSensor(args.tactile)}
        )
        aligner = SenseTwinObservationAligner.for_twin26() if args.twin26 else SenseTwinObservationAligner()
        collector = RealTeleopCollector(
            arm=arm,
            teleop=_DryRunTeleop(),
            cameras=cams,
            tactile_pads=tactile,
            aligner=aligner,
            calibrations=default_camera_calibrations(("scene", "wrist")),
            hz=eff_hz,
            action_space=args.action_space,
        )
        saved_indices = []
        for _ in range(int(args.episodes)):
            ep = collector.record_episode(int(args.max_steps))
            idx = append_episode_to_hdf5(
                args.out,
                ep,
                task_id=args.task_id,
                tactile_type=args.tactile,
                control_hz=eff_hz,
                action_space=args.action_space,
                success=bool(args.mark_success),
            )
            saved_indices.append(idx)
        print(f"[collect_real] OK (dry-run) | file={args.out} | space={args.action_space} | episodes={saved_indices}")
        return 0

    from real_world.station import RealHardwareStation

    hw_cfg = load_hardware_config(args.hardware_config)
    if args.hz is not None:
        hw_cfg = replace(
            hw_cfg,
            hz=float(args.hz),
            franka=replace(hw_cfg.franka, control_hz=float(args.hz)),
        )
    with RealHardwareStation(hw_cfg, enable_teleop=True) as station:
        assert station.arm is not None and station.teleop is not None
        tactile_kind = station.config.tactile_pads[0].backend if station.config.tactile_pads else "none"
        collector = RealTeleopCollector(
            arm=station.arm,
            teleop=station.teleop,
            cameras=station.cameras,
            tactile_pads=station.tactile_pads,
            aligner=station.aligner,
            calibrations=station.calibrations,
            hz=hw_cfg.hz,
            action_space=args.action_space,
        )
        saved_indices = []
        for ep_num in range(int(args.episodes)):
            print(f"[collect_real] Recording episode {ep_num + 1}/{args.episodes} ({args.max_steps} steps @ {hw_cfg.hz} Hz)...")
            ep = collector.record_episode(int(args.max_steps))
            idx = append_episode_to_hdf5(
                args.out,
                ep,
                task_id=args.task_id,
                tactile_type=tactile_kind,
                control_hz=hw_cfg.hz,
                action_space=args.action_space,
                success=bool(args.mark_success),
            )
            saved_indices.append(idx)
        print(f"[collect_real] OK | file={args.out} | space={args.action_space} | episodes={saved_indices}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
