"""CLI entry point for 30 Hz Sim-to-Real policy deployment on Franka, Flexiv, and Bimanual ALOHA 2."""
from __future__ import annotations

import sys as _sys; from pathlib import Path as _Path
_ROOT = str(_Path(__file__).resolve().parents[1])
if _ROOT not in _sys.path: _sys.path.insert(0, _ROOT)
from scripts._cuda_env import ensure_venv_cuda_ld_path as _ensure_cuda; _ensure_cuda()

import argparse
from dataclasses import dataclass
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
from sensetwin.learning.policies import (
    PI05Config,
    Pi05Policy,
    read_pi05_config,
)


@dataclass(frozen=True, slots=True)
class _PolicySource:
    payload: dict
    chunk_size: int
    obs_dim: int
    pi05_config: PI05Config | None = None


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="scripts/deploy_real.py",
        description=(
            "Deploy a SenseTwin checkpoint or remote Pi0.5 policy on "
            "Franka, Flexiv, or Bimanual ALOHA 2."
        ),
    )
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--checkpoint",
        type=Path,
        help="Path to trained `policy.pt`",
    )
    source.add_argument(
        "--policy-config",
        type=Path,
        help="Remote Pi0.5 policy configuration",
    )
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--openpi-host", default=None)
    ap.add_argument("--openpi-port", type=int, default=None)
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
        return _physical_hardware_refusal(args)
    source = _read_source(args)
    if _reject_source(args, source):
        return 2
    return _run_source(args, source)


def _reject_source(
    args: argparse.Namespace,
    source: _PolicySource,
) -> bool:
    """Refuses unsupported actions and invalid horizons."""
    return _reject_eef(source) or _reject_chunk_size(args, source)


def _physical_hardware_refusal(args: argparse.Namespace) -> int:
    print(
        f"[deploy_real] Physical hardware driver requested for "
        f"`{args.embodiment}`. Pass `--dry-run` to test without live "
        "robot Ethernet/USB, or wire your hardware `send_hook` in "
        "`real_world/robots.py`.",
        file=sys.stderr,
    )
    return 2


def _read_source(args: argparse.Namespace) -> _PolicySource:
    if args.policy_config is not None:
        config = read_pi05_config(
            args.policy_config,
            prompt=args.prompt,
            host=args.openpi_host,
            port=args.openpi_port,
        )
        return _PolicySource(
            payload={"model": "pi05", "config": config.to_dict()},
            chunk_size=int(config.chunk_size),
            obs_dim=int(config.state_dim),
            pi05_config=config,
        )
    payload = load_checkpoint(args.checkpoint)
    return _PolicySource(
        payload=payload,
        chunk_size=int(payload["config"]["chunk_size"]),
        obs_dim=int(payload["config"]["observation_dim"]),
    )


def _reject_chunk_size(
    args: argparse.Namespace,
    source: _PolicySource,
) -> bool:
    requested = args.chunk_execute_steps
    if requested is None or requested <= source.chunk_size:
        return False
    print(
        f"[deploy_real] --chunk-execute-steps {requested} exceeds "
        f"the model chunk {source.chunk_size}",
        file=sys.stderr,
    )
    return True


def _reject_eef(source: _PolicySource) -> bool:
    """Refuses real-world delta EEF before any policy can connect."""
    config = source.pi05_config
    if config is None or config.control_mode != "delta_eef":
        return False
    print(
        "[deploy_real] Pi0.5 delta_eef is not supported on real "
        "hardware because RealRobotArm has no Cartesian-delta command",
        file=sys.stderr,
    )
    return True


def _run_source(
    args: argparse.Namespace,
    source: _PolicySource,
) -> int:
    arm = make_dry_run_arm(args.embodiment, state_dim=source.obs_dim)
    cams = {"scene": MockRGBDCamera(), "wrist": MockRGBDCamera()}
    tactile = _tactile_pads(args.tactile)
    calibrations = default_camera_calibrations(("scene", "wrist"))
    audio_mel = np.full((64, 16, 1), -3.5, dtype=np.float32)
    runner = _build_runner(args, source, arm, cams, tactile)
    try:
        loop_rep = runner.run_loop(
            int(args.steps),
            calibrations=calibrations,
            audio_mel=audio_mel,
        )
    finally:
        runner.close()
    return _print_success(args, runner, loop_rep, source.payload)


def _tactile_pads(kind: str) -> dict:
    if kind == "none":
        return {}
    return {
        "pad_left": MockTactileSensor(kind),
        "pad_right": MockTactileSensor(kind),
    }


def _build_runner(
    args: argparse.Namespace,
    source: _PolicySource,
    arm,
    cameras: dict,
    tactile: dict,
) -> RealWorldPolicyRunner:
    if source.pi05_config is None:
        return RealWorldPolicyRunner(
            args.checkpoint,
            arm=arm,
            cameras=cameras,
            tactile_pads=tactile,
            hz=args.hz,
            device=args.device,
            execute_steps=args.chunk_execute_steps,
        )
    model = Pi05Policy(source.pi05_config, device=args.device)
    try:
        return RealWorldPolicyRunner.from_policy(
            model,
            arm=arm,
            cameras=cameras,
            tactile_pads=tactile,
            hz=args.hz,
            device=args.device,
            execute_steps=args.chunk_execute_steps,
        )
    except Exception:
        model.close()
        raise


def _print_success(
    args: argparse.Namespace,
    runner: RealWorldPolicyRunner,
    loop_rep: dict,
    payload: dict,
) -> int:
    last_act = loop_rep["last_action"]
    action_shape = None if last_act is None else last_act.shape
    print(
        f"[deploy_real] OK | model={payload.get('model')} | "
        f"embodiment={args.embodiment} | steps={args.steps} | "
        f"measured_hz={loop_rep['measured_hz']}/{args.hz} | "
        f"M={runner.prediction_steps} | N={runner.execution_steps} | "
        f"plans={runner.plans} | action_shape={action_shape}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
