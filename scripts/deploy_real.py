"""CLI entry point for 30 Hz Sim-to-Real policy deployment on Franka, Flexiv, and Bimanual ALOHA 2."""
from __future__ import annotations

import sys as _sys; from pathlib import Path as _Path
_ROOT = str(_Path(__file__).resolve().parents[1])
if _ROOT not in _sys.path: _sys.path.insert(0, _ROOT)
from scripts._cuda_env import ensure_venv_cuda_ld_path as _ensure_cuda; _ensure_cuda()

import argparse
from pathlib import Path
import sys
import numpy as np

from real_world.deploy import RealWorldPolicyRunner
from real_world.robots import (
    EMBODIMENT_SPECS,
    MockRGBDCamera,
    MockTactileSensor,
    default_camera_calibrations,
    make_dry_run_arm,
)
from sensetwin.learning.policies.checkpoint import load_checkpoint


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="scripts/deploy_real.py",
        description="Deploy a trained SenseTwin checkpoint (`act`, `dp`, `dp3`, `ode`, `vla_wam`) on Franka, Flexiv, or Bimanual ALOHA 2.",
    )
    ap.add_argument("--checkpoint", type=Path, required=True, help="Path to trained `policy.pt`")
    ap.add_argument(
        "--embodiment",
        choices=tuple(sorted(EMBODIMENT_SPECS)),
        default="franka",
        help="Target physical robot platform (`franka`, `flexiv`, or `aloha2`)",
    )
    ap.add_argument("--tactile", choices=("gelsight", "xense", "none"), default="gelsight", help="Physical tactile sensor family")
    ap.add_argument("--hz", type=float, default=30.0, help="Closed-loop control frequency [Hz]")
    ap.add_argument("--steps", type=int, default=16, help="Number of closed-loop control steps to execute")
    ap.add_argument(
        "--chunk-execute-steps",
        type=_positive_int,
        default=None,
        metavar="N",
        help="Execute N actions from each M-step prediction before replanning "
        "(default: ceil(M / 2); N=M is complete open-loop)",
    )
    ap.add_argument("--device", type=str, default="cpu", help="Torch inference device (`cuda:0` or `cpu`)")
    ap.add_argument("--dry-run", action="store_true", help="Run full observation alignment & policy chunking against hardware loopback")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.dry_run:
        print(
            f"[deploy_real] Physical hardware driver requested for `{args.embodiment}`. "
            f"Pass `--dry-run` to test without live robot Ethernet/USB, or wire your hardware `send_hook` in `real_world/robots.py`.",
            file=sys.stderr,
        )
        return 2

    payload = load_checkpoint(args.checkpoint)
    chunk_size = int(payload["config"]["chunk_size"])
    if (
        args.chunk_execute_steps is not None
        and args.chunk_execute_steps > chunk_size
    ):
        print(
            f"[deploy_real] --chunk-execute-steps "
            f"{args.chunk_execute_steps} exceeds the model chunk {chunk_size}",
            file=sys.stderr,
        )
        return 2
    obs_dim = int(payload["config"]["observation_dim"])
    arm = make_dry_run_arm(args.embodiment, state_dim=obs_dim)
    cams = {"scene": MockRGBDCamera(), "wrist": MockRGBDCamera()}
    tac = (
        {}
        if args.tactile == "none"
        else {"pad_left": MockTactileSensor(args.tactile), "pad_right": MockTactileSensor(args.tactile)}
    )
    cals = default_camera_calibrations(("scene", "wrist"))
    audio_mel = np.full((64, 16, 1), -3.5, dtype=np.float32)

    runner = RealWorldPolicyRunner(
        args.checkpoint,
        arm=arm,
        cameras=cams,
        tactile_pads=tac,
        hz=args.hz,
        device=args.device,
        execute_steps=args.chunk_execute_steps,
    )
    loop_rep = runner.run_loop(int(args.steps), calibrations=cals, audio_mel=audio_mel)
    last_act = loop_rep["last_action"]

    print(
        f"[deploy_real] OK | model={payload.get('model')} | embodiment={args.embodiment} | "
        f"steps={args.steps} | measured_hz={loop_rep['measured_hz']}/{args.hz} | M={runner.prediction_steps} | "
        f"N={runner.execution_steps} | plans={runner.plans} | "
        f"action_shape={None if last_act is None else last_act.shape}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
