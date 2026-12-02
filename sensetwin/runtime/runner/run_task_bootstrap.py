"""The runner stages that open, check, and record a run's runtime context."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import sensetwin.assets as assets
from sensetwin.envs.env import TaskEnv
from sensetwin.learning.visualization import viewer_cfg, viewer_url
from sensetwin.runtime.instance import SimInstance
from sensetwin.runtime.plan import RunPlan, TaskSlot
from sensetwin.runtime.runlog import RunDir
from sensetwin.runtime.runner.run_task_recording import control_rate
from sensetwin.runtime.runner.run_task_trials import trial_budget
from sensetwin.runtime.trials import TrialPlan
from sensetwin.sim.config import InstanceCfg, InstanceSpecError
from sensetwin.sim.install.session import (
    RuntimeDepsCfg,
    boot,
    refused,
    vram_budget_mib,
)


def open_run_dir(
    args: argparse.Namespace,
    info: Any,
) -> tuple[dict, RunDir, Path | None] | int:
    """Opens the run directory after collecting the asset-state report."""
    try:
        report = assets_report()
    except assets.AssetCacheError as exc:
        print(f"asset cache problem: {exc}", file=sys.stderr)
        return 2
    run = RunDir(args.run_root, info)
    recorded = run.path / "view.rrd" if args.view == "rerun" else None
    return report, run, recorded


def assets_report() -> dict:
    """Returns the cache status of every asset set a task may need."""
    from sensetwin.runtime.runner.run_task_identity import assets_report

    return assets_report()


def boot_run_deps(
    args: argparse.Namespace,
    built_views: Sequence[str],
    cfg: Any,
    run: RunDir,
) -> int | None:
    """Checks or installs the dependencies and records their verdict."""
    if args.deps == "off":
        return None
    # Record the dependency verdict before building the scene so a failure
    # identifies the stack. Task-selected renderers are part of the check;
    # a missing GPU runtime should not surface first as a scene import error.
    deps = boot(
        _deps_config(args, built_views, cfg),
        run=run,
        capability_target=TaskEnv,
    )
    print(f"[run] deps: {deps.one_line()}")
    if _show_deps_report(args, deps):
        print(deps)
    return _dependency_refusal(run, deps)


def _dependency_refusal(run: RunDir, deps: Any) -> int | None:
    if not deps.ok:
        return _write_dependency_refusal(run, deps)
    return None


def _write_dependency_refusal(run: RunDir, deps: Any) -> int:
    refusal = (
        "the dependencies refused this run: "
        f"{', '.join(refused(deps))} (see deps.json)"
    )
    run.close({"error": refusal})
    print(f"[run] {refusal}", file=sys.stderr)
    return 1


def _deps_config(
    args: argparse.Namespace,
    built_views: Sequence[str],
    cfg: Any,
) -> RuntimeDepsCfg:
    return RuntimeDepsCfg(
        install=(args.deps == "auto"),
        upgrade=bool(args.deps_upgrade),
        strict=bool(args.deps_strict),
        asset_root=assets.cache_root(),
        vision_tier=_vision_tier(built_views),
        renderers=_renderers(cfg),
        visualizers=_visualizers(args.view),
        vram_mib=_requested_vram(args),
    )


def _vision_tier(built_views: Sequence[str]) -> str:
    return "rgbd" if built_views else "state"


def _renderers(cfg: Any) -> tuple[str, ...] | None:
    paths = cfg.sensors.renderer_paths()
    return paths or None


def _visualizers(view: str) -> tuple[str, ...]:
    if view == "none":
        return ()
    return (view,)


def _requested_vram(args: argparse.Namespace) -> float:
    if args.deps_vram is None:
        return vram_budget_mib(args.num_envs)
    return float(args.deps_vram)


def _show_deps_report(
    args: argparse.Namespace,
    deps: Any,
) -> bool:
    return args.deps_report or not deps.ok or deps.repaired


def apply_instance(
    args: argparse.Namespace,
    cfg: Any,
    task_id: str,
    run: RunDir,
    recorded: Path | None,
) -> InstanceCfg | int:
    """Applies and verifies the process-level simulation configuration."""
    # InstanceCfg is the single writer for process-level settings; the task
    # config owns the scene and MDP. Verify the resolved physics requirement
    # before any expensive scene construction begins.
    instance = InstanceCfg(
        device=args.device,
        num_envs=args.num_envs,
        physics_preset=args.physics_preset,
        cuda_graph=bool(args.cuda_graph),
        seed=args.seed,
        viewer=args.view,
        viewer_envs=args.view_envs,
        viewer_port=args.view_port,
        viewer_record_to=str(recorded) if recorded is not None else None,
    )
    try:
        instance.apply(cfg, visualizer_cfg_factory=viewer_cfg)
        instance.verify({task_id: cfg.physics_requirement}, context=task_id)
    except InstanceSpecError as exc:
        run.close({"error": str(exc)})
        print(f"{exc}", file=sys.stderr)
        return 3
    return instance


def scene_warnings(
    args: argparse.Namespace,
    task_id: str,
    controller_name: str,
    cfg: Any,
    trials: TrialPlan,
    run: RunDir,
) -> int | None:
    """Reports or refuses a wave the configured run cannot honor."""
    # Warnings describe one wave, not the entire trial plan: a wave opens one
    # trial per environment, and later waves reuse those environments.
    probe = RunPlan(
        slots=(
            TaskSlot(
                task_id=task_id,
                controller=controller_name,
                num_envs=args.num_envs,
                episodes=min(args.episodes, args.num_envs),
            ),
        )
    )
    probe_wave = probe.waves()[0]
    names = probe.names_for(probe_wave)
    # A horizon shorter than the controller budget looks like a controller
    # failure: the episode ends unsuccessfully while the expert is still
    # working. Report it before paying for that run.
    warnings = SimInstance.horizon_warnings(cfg, probe_wave, names)
    _print_warnings(warnings)
    budget_warning = trial_budget(
        trials,
        num_envs=args.num_envs,
        horizon=int(
            round(float(cfg.episode_length_s) * control_rate(cfg))
        ),
        max_steps=args.max_steps,
    )
    _print_budget_warning(budget_warning)
    # A controller without per-environment reset produces one usable episode
    # per environment. Refuse reuse before simulating trajectories known to be
    # invalid after the first episode.
    reuse = SimInstance.reuse_warnings(cfg, probe_wave, names)
    return _refuse_reuse(run, reuse)


def _print_warnings(warnings: Sequence[str]) -> None:
    for warning in warnings:
        print(f"[run] WARNING: {warning}", file=sys.stderr)


def _print_budget_warning(warning: str | None) -> None:
    if warning is not None:
        print(f"[run] WARNING: {warning}", file=sys.stderr)


def _refuse_reuse(
    run: RunDir,
    reuse: Sequence[str],
) -> int | None:
    if not reuse:
        return None
    run.close({"error": " ".join(reuse)})
    for warning in reuse:
        print(f"[run] {warning}", file=sys.stderr)
    return 3


def write_run_record(
    run: RunDir,
    cfg: Any,
    instance: InstanceCfg,
    report: dict,
    config_file: Any,
    task_id: str,
    args: argparse.Namespace,
) -> None:
    """Writes the resolved run identity beside its artifacts."""
    run.write_json("config.json", cfg.to_dict())
    run.write_json("instance.json", instance.as_dict())
    run.write_json("assets.json", report)
    if config_file is not None:
        # Keep both the source file and resolved config: they differ by omitted
        # fields and derived values, and both are needed to explain the run.
        run.write_json(
            "task_config.json",
            {
                "path": str(config_file.path),
                "task": config_file.task_id,
                "settings": config_file.settings,
            },
        )
    print(f"[run] {run.path}")
    source = f" (from {config_file.path})" if config_file else ""
    print(f"[run] task {task_id}{source}")
    print(
        f"[run] instance: {args.physics_preset} resolution, "
        f"{args.num_envs} envs on {args.device}, seed {args.seed}"
    )
    states = ", ".join(
        f"{name}={state['status']}" for name, state in report.items()
    )
    print(f"[run] assets: {states}")


def viewer_address(
    args: argparse.Namespace,
    cfg: Any,
    recorded: Path | None,
) -> str | None:
    """Returns and reports the selected viewer's address."""
    if args.view == "none":
        return None
    # The viewer was selected before scene construction. This stage only
    # reports the address the registered visualizer will serve.
    viewer = cfg.sim.visualizer_cfgs[0]
    url = viewer_url(args.view, viewer)
    print(
        f"[run] viewing with '{args.view}'"
        f"{_viewer_suffix(url, recorded)}"
    )
    return url


def _viewer_suffix(url: str | None, recorded: Path | None) -> str:
    address = f" - open {url}" if url else ""
    target = f" - recording to {recorded}" if recorded else ""
    return address + target
