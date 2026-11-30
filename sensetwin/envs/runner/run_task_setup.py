"""The run's own setup: its identity, its directory, the dependency seam, the instance and its warnings.

Before a scene exists a run has already decided a lot about itself — which arm it uses, what its recording will hold,
which trials it is counting — and every one of those statements is recorded in the run directory rather than infered
from the artifacts afterwards. This file holds the stages of the tool's ``main`` that build that record, open the run
directory, boot the dependency seam and refuse a plan, a video flag or an instance the run cannot honour.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import sensetwin.assets as assets
from sensetwin.sim.deps.session import RuntimeDepsCfg, boot, refused, vram_budget_mib
from sensetwin.learning.export import ActionRepresentation, ActionSpace
from sensetwin.sim.logger import RunDir, RunInfo
from sensetwin.sim.runtime.cfg import InstanceCfg, InstanceSpecError
from sensetwin.sim.runtime.instance import SimInstance
from sensetwin.sim.runtime.plan import RunPlan, TaskSlot
from sensetwin.sim.runtime.trials import TrialPlan
from sensetwin.envs.kit import plant_name
from sensetwin.envs.runner.run_task_recording import control_rate
from sensetwin.envs.runner.run_task_trials import trial_budget
from sensetwin.learning.visualization import viewer_url


def assets_report() -> dict:
    """Returns the cache status of every asset set the task may need.

    Returns:
        Asset name to ``{"status": ..., "root": ...}``.
    """
    root = assets.cache_root()
    return {
        name: {"status": assets.available()[name].value, "root": str(root / name)}
        for name in assets.spec_names()
    }


def run_identity(
    args: argparse.Namespace,
    controller_name: str,
    cfg: Any,
    declared_observe: Sequence[str],
    built_views: Sequence[str],
    keep_frames: bool,
    video_fps: float,
    video_env: int,
    frame_envs: int,
    diagnostics: Sequence[str],
    declared_views: Sequence[str],
    config_file: Any,
    sensor_file: Any,
    task_id: str,
    mode: str,
) -> RunInfo:
    extra = {
        "controller": controller_name,
        # The arm the run's physics was built with, which is the one fact about a demonstration nothing downstream can
        # recover: two collections of the same task on the two arms differ in their joint commands by the gravity load
        # alone, and a dataset that does not say which arm it came from cannot be compared with one that does.
        "plant": plant_name(
            scripted=bool(getattr(cfg, "robot_high_pd", False)),
            gravity_compensated=bool(getattr(cfg, "robot_gravity_compensated", False)),
        ),
        "max_steps": args.max_steps,
        "cuda_graph": bool(args.cuda_graph),
        "physics_preset": args.physics_preset,
        "device": args.device,
        "view": args.view,
        # What the run is counting and which seeds it will use, so a directory says which trials it holds without a
        # reader having to infer them from the episodes: `runtime.trials` is the one place that arithmetic lives.
        "trials": {
            "start_seed": args.seed,
            "trials": args.episodes,
            "successes_wanted": args.successes,
        },
        # The views whose frames are an *observation* rather than only a recording, which is the one thing about this
        # run a reader of its directory cannot infer: `spec.json` declares the group, and this says it in the run's own
        # identity beside what the recording keeps.
        "observed_cameras": list(declared_observe),
        # Every mode writes a recording (`recording.json` names it), and the frames are the part that costs: this says
        # in the run's identity what the recording will hold, so a run directory does not have to be opened to find out.
        "recording": {
            "views": list(built_views) if keep_frames else [],
            "frame_encoding": args.video_encoding if keep_frames else None,
            "fps": video_fps,
            "env_index": video_env if keep_frames else None,
            "frame_envs": frame_envs if keep_frames and built_views else 0,
            "diagnostics": list(diagnostics),
        },
        # What the run *stated* about its cameras, which is not the same as what it built or what it stored: a
        # state-only run declares the views a later drawing has to rebuild and builds none of them, so the recording
        # alone cannot say whether this run's pictures were ever rendered. One entry says which of the three it was.
        "cameras": {
            "declared_views": list(declared_views),
            "declared_observe": list(declared_observe),
            "built": bool(built_views),
            "state_only": not bool(args.camera),
        },
    }
    if args.checkpoint:
        extra["checkpoint"] = args.checkpoint
        extra["policy_groups"] = args.policy_groups or "the checkpoint's own"
    if config_file is not None:
        extra["task_config"] = str(config_file.path)
    if sensor_file is not None:
        extra["sensor_config"] = str(sensor_file.path)
    if args.export:
        # Said in the run's identity as well as in its own file: a run directory that contains datasets should say so
        # from `run.json`, without a reader having to list the tree to find out.
        extra["export"] = {
            "formats": sorted(set(args.export)),
            "spaces": args.export_space or [str(ActionSpace.JOINT)],
            "representations": args.export_representation or [str(ActionRepresentation.ABSOLUTE)],
            "chunk_size": args.export_chunk,
        }
    info = RunInfo(
        task_id=task_id,
        mode=mode,
        seed=args.seed,
        num_envs=args.num_envs,
        tag=args.tag,
        extra=extra,
    )
    return info


def open_run_dir(args: argparse.Namespace, info: RunInfo) -> tuple[dict, RunDir, Path | None] | int:
    try:
        report = assets_report()
    except assets.AssetCacheError as exc:  # pragma: no cover - defensive
        print(f"asset cache problem: {exc}", file=sys.stderr)
        return 2
    run = RunDir(args.run_root, info)
    recorded = run.path / "view.rrd" if args.view == "rerun" else None
    return report, run, recorded


def boot_run_deps(
    args: argparse.Namespace, built_views: Sequence[str], cfg: Any, run: RunDir
) -> int | None:
    # Module 01's seam, asked here for two reasons. The run directory exists, so the answer is *recorded* in it —
    # `deps.json` says what this run was running on, which is the first question a failure raises and the one a
    # directory otherwise cannot answer. And nothing has been built yet, so a missing package costs a message rather
    # than a scene build. The vision tier is the *task's* own (a task with no camera view asks a camera for nothing);
    # the VRAM budget is the width's. **The rendering paths are the task's too**: a run that names ``renderer: ovrtx``
    # has chosen that path, so the seam is told to judge and repair it rather than leaving a 1.2-2.0 GB runtime to be
    # discovered as an import error while the scene is built — and a run drawing with the Warp tracer names none, which
    # leaves the answer to the machine (`docs/01-dependencies` §11).
    if args.deps != "off":
        deps = boot(
            RuntimeDepsCfg(
                install=(args.deps == "auto"),
                upgrade=bool(args.deps_upgrade),
                strict=bool(args.deps_strict),
                asset_root=assets.cache_root(),
                vision_tier="rgbd" if built_views else "state",
                renderers=cfg.sensors.renderer_paths() or None,
                visualizers=() if args.view == "none" else (args.view,),
                vram_mib=(
                    float(args.deps_vram) if args.deps_vram is not None else vram_budget_mib(args.num_envs)
                ),
            ),
            run=run,
        )
        print(f"[run] deps: {deps.one_line()}")
        if args.deps_report or not deps.ok or deps.repaired:
            print(deps)
        if not deps.ok:
            refusal = f"the dependencies refused this run: {', '.join(refused(deps))} (see deps.json)"
            run.close({"error": refusal})
            print(f"[run] {refusal}", file=sys.stderr)
            return 1
    return None


def apply_instance(
    args: argparse.Namespace, cfg: Any, task_id: str, run: RunDir, recorded: Path | None
) -> InstanceCfg | int:
    # The instance owns the resolution, the width, the seed, the device, the capture flag and the viewer; the task
    # config owns the scene and the MDP. `apply` is the single writer of the first set, so the run record and the built
    # simulation cannot disagree about what was run — and the task's own `physics_requirement` is checked against the
    # supply here, before anything is built, rather than discovered as a bad grasp twenty minutes later.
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
        instance.apply(cfg)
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
    # A horizon shorter than the controller's own step budget looks exactly like a controller failure, so it is said out loud:
    # the episode ends, success is False, and nothing in the record separates "the controller failed" from "the episode
    # ended while it was still working". Measured on the expert over 64 layouts: 0 of 64 at an 8 s horizon against 63
    # of 64 at 22 s, which is why the task now declares 22 s.
    #
    # The probe describes a **wave** and not the run: a wave opens one trial in each environment, so the ratio both
    # checks below are about - episodes against environments - is the wave's and never the run's. A run of 200 trials in
    # 64 environments is four waves of 64, and it is four waves because the first 64 environments each run one trial
    # before any of them runs a second (`runtime.trials.TrialPlan.assign`).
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
    for warning in SimInstance.horizon_warnings(cfg, probe_wave, probe.names_for(probe_wave)):
        print(f"[run] WARNING: {warning}", file=sys.stderr)
    warning = trial_budget(
        trials,
        num_envs=args.num_envs,
        horizon=int(round(float(cfg.episode_length_s) * control_rate(cfg))),
        max_steps=args.max_steps,
    )
    if warning is not None:
        print(f"[run] WARNING: {warning}", file=sys.stderr)
    # A controller that cannot restart per environment produces one usable episode per environment and garbage after
    # that - see SimInstance.reuse_warnings for the measurement, and the wave loop below for what makes it safe here:
    # every wave runs one trial per environment and restarts the controller between waves. This is therefore the
    # assertion of that invariant - it cannot fire unless a wave hands out more trials than the run has environments -
    # and it stays a refusal rather than a warning, because a wave that broke it would spend a horizon of simulation per
    # environment on trajectories the measurement above says are unusable.
    reuse = SimInstance.reuse_warnings(cfg, probe_wave, probe.names_for(probe_wave))
    if reuse:
        run.close({"error": " ".join(reuse)})
        for warning in reuse:
            print(f"[run] {warning}", file=sys.stderr)
        return 3
    return None


def write_run_record(
    run: RunDir,
    cfg: Any,
    instance: InstanceCfg,
    report: dict,
    config_file: Any,
    task_id: str,
    args: argparse.Namespace,
) -> None:
    run.write_json("config.json", cfg.to_dict())
    run.write_json("instance.json", instance.as_dict())
    run.write_json("assets.json", report)
    if config_file is not None:
        # What the *file* said, next to the config it resolved to: the two differ by every field the file left alone,
        # and by every derived field, so a run record that kept only one of them could not be read back into a file.
        run.write_json(
            "task_config.json",
            {"path": str(config_file.path), "task": config_file.task_id, "settings": config_file.settings},
        )
    print(f"[run] {run.path}")
    print(f"[run] task {task_id}" + (f" (from {config_file.path})" if config_file is not None else ""))
    print(f"[run] instance: {args.physics_preset} resolution, {args.num_envs} envs on {args.device}, seed {args.seed}")
    print(f"[run] assets: " + ", ".join(f"{name}={state['status']}" for name, state in report.items()))


def viewer_address(args: argparse.Namespace, cfg: Any, recorded: Path | None) -> str | None:
    url: str | None = None
    # The viewer is selected *before* the scene is built: `is_rendering` is read once per step by the warp env and
    # decides whether `sim.render()` is called at all. `instance.apply` above is what selected it, so this only reports
    # the address to open.
    if args.view != "none":
        viewer = cfg.sim.visualizer_cfgs[0]
        url = viewer_url(args.view, viewer)
        print(f"[run] viewing with '{args.view}'" + (f" - open {url}" if url else "") +
              (f" - recording to {recorded}" if recorded else ""))
    return url
