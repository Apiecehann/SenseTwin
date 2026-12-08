"""CLI entry point for 30 Hz Sim-to-Real policy deployment and zero-motion preflight on physical robots."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_ROOT = str(_Path(__file__).resolve().parents[1])
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)

import argparse
from dataclasses import dataclass, replace
from pathlib import Path
import sys
from typing import Any
import numpy as np

from real_world.config import RealHardwareConfig, load_hardware_config
from real_world.doctor import format_doctor_report, run_hardware_doctor
from real_world.robots import (
    EMBODIMENT_SPECS,
    MockRGBDCamera,
    MockTactileSensor,
    default_camera_calibrations,
    make_dry_run_arm,
    validate_policy_for_embodiment,
)


@dataclass(frozen=True, slots=True)
class _PolicySource:
    payload: dict[str, Any]
    chunk_size: int
    obs_dim: int
    action_dim: int
    space: str
    representation: str
    state_group: str
    action_names: tuple[str, ...]
    pi05_config: Any = None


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
            "Franka, Flexiv, or Bimanual ALOHA 2, or run --doctor preflight."
        ),
    )
    source = ap.add_mutually_exclusive_group(required=False)
    source.add_argument("--checkpoint", type=Path, help="Path to trained `policy.pt`")
    source.add_argument("--policy-config", type=Path, help="Remote Pi0.5 policy configuration")
    ap.add_argument(
        "--hardware-config",
        type=Path,
        default=None,
        help="Path to physical station YAML (e.g. `configs/real_world/franka_fr3_fudan.yaml`)",
    )
    ap.add_argument(
        "--doctor",
        action="store_true",
        help="Run zero-motion, passive read-only hardware diagnostics and exit",
    )
    ap.add_argument(
        "--offline",
        action="store_true",
        help="With `--doctor`, run static host inventory without requiring active FCI or unshared USB ports",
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
    ap.add_argument(
        "--tactile",
        choices=("gelsight", "xense", "none"),
        default="gelsight",
        help="Physical tactile sensor family",
    )
    ap.add_argument(
        "--hz",
        type=float,
        default=None,
        help="Override closed-loop control frequency [Hz] (defaults to station YAML `hz` or 30 Hz)",
    )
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
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Run full observation alignment & policy chunking against hardware loopback",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.doctor:
        return _run_doctor(args)
    if args.checkpoint is None and args.policy_config is None:
        parser.error("one of the arguments --checkpoint --policy-config is required unless --doctor is set")
    if not args.dry_run and args.hardware_config is None:
        return _physical_hardware_refusal(args)

    hw_cfg: RealHardwareConfig | None = None
    if args.hardware_config is not None and not args.dry_run:
        hw_cfg = load_hardware_config(args.hardware_config)
        if args.hz is not None:
            hw_cfg = replace(
                hw_cfg,
                hz=float(args.hz),
                franka=replace(hw_cfg.franka, control_hz=float(args.hz)),
            )

    source = _read_source(args)
    if _reject_source(args, source, hw_cfg):
        return 2
    if args.dry_run:
        return _run_dry_source(args, source)
    assert hw_cfg is not None
    return _run_live_source(args, source, hw_cfg)


def _run_doctor(args: argparse.Namespace) -> int:
    default_hz = float(args.hz) if args.hz is not None else 30.0
    hw_cfg = (
        load_hardware_config(args.hardware_config)
        if args.hardware_config is not None
        else RealHardwareConfig(embodiment=args.embodiment, hz=default_hz)
    )
    passed, checks = run_hardware_doctor(hw_cfg, offline=bool(args.offline))
    print(format_doctor_report(checks, offline=bool(args.offline)))
    return 0 if passed else 1


def _reject_source(
    args: argparse.Namespace,
    source: _PolicySource,
    hw_cfg: RealHardwareConfig | None,
) -> bool:
    """Refuses incompatible checkpoints, unsupported spaces, and invalid horizons BEFORE opening hardware."""
    target_emb = hw_cfg.embodiment if hw_cfg is not None else args.embodiment
    reason = validate_policy_for_embodiment(
        embodiment=target_emb,
        space=source.space,
        representation=source.representation,
        obs_dim=source.obs_dim,
        action_dim=source.action_dim,
        state_group=source.state_group,
        action_names=source.action_names,
    )
    if reason is not None:
        print(f"[deploy_real] Policy rejected for {target_emb!r}: {reason}", file=sys.stderr)
        return True
    return _reject_chunk_size(args, source)


def _physical_hardware_refusal(args: argparse.Namespace) -> int:
    print(
        f"[deploy_real] Physical hardware deployment requested for `{args.embodiment}`. "
        "Pass `--hardware-config configs/real_world/franka_fr3_fudan.yaml` for live control, "
        "`--doctor` for zero-motion preflight, or `--dry-run` for loopback verification.",
        file=sys.stderr,
    )
    return 2


def _read_source(args: argparse.Namespace) -> _PolicySource:
    if args.policy_config is not None:
        from sensetwin.learning.policies import read_pi05_config

        config = read_pi05_config(
            args.policy_config,
            prompt=args.prompt,
            host=args.openpi_host,
            port=args.openpi_port,
        )
        is_eef = config.control_mode == "delta_eef"
        return _PolicySource(
            payload={"model": "pi05", "config": config.to_dict()},
            chunk_size=int(config.chunk_size),
            obs_dim=int(config.state_dim),
            action_dim=7 if is_eef else int(config.action_dim),
            space="ee" if is_eef else "joint",
            representation="delta" if is_eef else "absolute",
            state_group="eef" if is_eef else "policy",
            action_names=(),
            pi05_config=config,
        )
    from sensetwin.learning.policies.checkpoint import identity_of, load_checkpoint

    payload = load_checkpoint(args.checkpoint)
    ident = identity_of(payload)
    cfg = payload["config"]
    groups = ident.groups or tuple(payload.get("groups", ())) or ("policy",)
    act_names = tuple(payload.get("action_names", ident.action_names) or ())
    return _PolicySource(
        payload=payload,
        chunk_size=int(cfg["chunk_size"]),
        obs_dim=int(cfg["observation_dim"]),
        action_dim=int(cfg["action_dim"]),
        space=str(ident.space or "joint"),
        representation=str(ident.representation or "absolute"),
        state_group=str(groups[0]) if groups else "policy",
        action_names=act_names,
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


def _run_dry_source(
    args: argparse.Namespace,
    source: _PolicySource,
) -> int:
    arm = make_dry_run_arm(args.embodiment)
    cams = {"scene": MockRGBDCamera(), "wrist": MockRGBDCamera()}
    tactile = _tactile_pads(args.tactile)
    calibrations = default_camera_calibrations(("scene", "wrist"))
    audio_mel = np.full((64, 16, 1), -3.5, dtype=np.float32)
    eff_hz = float(args.hz) if args.hz is not None else EMBODIMENT_SPECS[args.embodiment].default_hz
    runner = _build_runner(args, source, arm, cams, tactile, hz=eff_hz)
    try:
        loop_rep = runner.run_loop(
            int(args.steps),
            calibrations=calibrations,
            audio_mel=audio_mel,
        )
    finally:
        runner.close()
    return _print_success(args.embodiment, args.steps, runner, loop_rep, source.payload)


def _run_live_source(
    args: argparse.Namespace,
    source: _PolicySource,
    hw_cfg: RealHardwareConfig,
) -> int:
    from real_world.station import RealHardwareStation

    with RealHardwareStation(hw_cfg, enable_teleop=False) as station:
        assert station.arm is not None
        runner = _build_runner(
            args,
            source,
            station.arm,
            station.cameras,
            station.tactile_pads,
            aligner=station.aligner,
            hz=hw_cfg.hz,
        )
        try:
            loop_rep = runner.run_loop(
                int(args.steps),
                calibrations=station.calibrations,
            )
        finally:
            runner.close()
        return _print_success(hw_cfg.embodiment, args.steps, runner, loop_rep, source.payload)


def _tactile_pads(kind: str) -> dict[str, Any]:
    if kind == "none":
        return {}
    return {
        "pad_left": MockTactileSensor(kind),
        "pad_right": MockTactileSensor(kind),
    }


def _build_runner(
    args: argparse.Namespace,
    source: _PolicySource,
    arm: Any,
    cameras: dict[str, Any],
    tactile: dict[str, Any],
    *,
    aligner: Any = None,
    hz: float = 30.0,
) -> Any:
    from real_world.deploy import RealWorldPolicyRunner

    if source.pi05_config is None:
        return RealWorldPolicyRunner(
            args.checkpoint,
            arm=arm,
            cameras=cameras,
            tactile_pads=tactile,
            aligner=aligner,
            hz=hz,
            device=args.device,
            execute_steps=args.chunk_execute_steps,
            payload=source.payload,
        )
    from sensetwin.learning.policies import Pi05Policy

    model = Pi05Policy(source.pi05_config, device=args.device)
    try:
        return RealWorldPolicyRunner.from_policy(
            model,
            arm=arm,
            cameras=cameras,
            tactile_pads=tactile,
            aligner=aligner,
            hz=hz,
            device=args.device,
            execute_steps=args.chunk_execute_steps,
        )
    except Exception:
        model.close()
        raise


def _print_success(
    embodiment: str,
    steps: int,
    runner: Any,
    loop_rep: dict[str, Any],
    payload: dict[str, Any],
) -> int:
    last_act = loop_rep["last_action"]
    action_shape = None if last_act is None else last_act.shape
    print(
        f"[deploy_real] OK | model={payload.get('model')} | "
        f"embodiment={embodiment} | steps={steps} | "
        f"measured_hz={loop_rep['measured_hz']}/{loop_rep['target_hz']} | "
        f"M={runner.prediction_steps} | N={runner.execution_steps} | "
        f"plans={runner.plans} | action_shape={action_shape}"
    )
    return 0


if __name__ == "__main__":
    from scripts._cuda_env import ensure_venv_cuda_ld_path as _ensure_cuda

    _ensure_cuda()
    raise SystemExit(main())
