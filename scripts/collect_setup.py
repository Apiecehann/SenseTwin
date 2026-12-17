"""Builds the live state required by multimodal collection."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Any

from scripts.collect_args import (
    SINGLE_ENV_SONIC_TASKS,
    audio_renderer,
    resolve_controller_and_horizon,
    validate_audio_renderer,
)
from sensetwin.runtime.runner.run_task_audio import open_run_task_audio


@dataclass(frozen=True, slots=True)
class ArtifactPaths:
    """Stable output locations for standalone collection artefacts."""

    root: Path
    geometry: Path
    visuals: Path
    audio: Path
    dataset: Path


@dataclass(slots=True)
class CollectionSetup:
    """Live and derived state shared by a collection run."""

    args: argparse.Namespace
    paths: ArtifactPaths
    cfg: Any
    env: Any
    specs: dict[str, dict[str, Any]]
    ep_recorder: Any
    controller: Any
    trial_plan: Any
    num_envs: int
    target_eps: int
    fps: float
    spec_hash: str
    state_groups: tuple[str, ...]
    started_at: float
    audio_capture: Any = None


def prepare_collection(args: argparse.Namespace) -> CollectionSetup:
    """Builds the environment while preserving collection defaults."""
    from sensetwin.envs.registry import (
        load_env,
        register_all,
        resolve_task_id,
    )

    register_all()
    started_at = time.monotonic()
    paths = _artifact_paths(Path(args.out).resolve())
    num_envs = max(1, int(args.num_envs))
    target_eps = max(1, int(args.episodes))
    canonical = resolve_task_id(str(args.task))
    _validate_task_shape(canonical, num_envs, target_eps)
    control, horizon = resolve_controller_and_horizon(
        canonical,
        str(args.controller),
        args.max_steps,
    )
    args.controller = control
    args.max_steps = horizon
    cfg = _configure_task(args, canonical, num_envs)
    env = load_env(canonical)(cfg=cfg)
    audio_capture = open_run_task_audio(env, paths.audio)
    fps = float(
        round(1.0 / (float(cfg.sim.dt) * float(cfg.decimation)), 3)
    )
    specs = _sensor_specs(env, args)
    state_groups = _state_groups(env)
    recorder = _episode_recorder(env, args, fps, state_groups)
    return CollectionSetup(
        args=args,
        paths=paths,
        cfg=cfg,
        env=env,
        specs=specs,
        ep_recorder=recorder,
        controller=_controller(args, env),
        trial_plan=_trial_plan(args, num_envs, target_eps),
        num_envs=num_envs,
        target_eps=target_eps,
        fps=fps,
        spec_hash=env.spec.spec_hash(),
        state_groups=state_groups,
        started_at=started_at,
        audio_capture=audio_capture,
    )


def _artifact_paths(root: Path) -> ArtifactPaths:
    paths = ArtifactPaths(
        root=root,
        geometry=root / "geometry_3d",
        visuals=root / "visuals",
        audio=root / "audio",
        dataset=root / "dataset",
    )
    for path in (
        root,
        paths.geometry,
        paths.visuals,
        paths.audio,
        paths.dataset,
    ):
        path.mkdir(parents=True, exist_ok=True)
    return paths


def _validate_task_shape(
    canonical: str,
    num_envs: int,
    target_eps: int,
) -> None:
    if canonical not in SINGLE_ENV_SONIC_TASKS or num_envs == 1:
        return
    raise ValueError(
        f"{canonical} requires `--num-envs 1` (got {num_envs}). "
        f"Pass `--num-envs 1 --episodes {target_eps}`."
    )


def _configure_task(
    args: argparse.Namespace,
    canonical: str,
    num_envs: int,
) -> Any:
    from sensetwin.sensors.presets import lab_real2sim_entries
    from sensetwin.sensors.tactile.backends.newton_pad import (
        PAD_COUPLING_PROXY,
    )

    pbr = audio_renderer(args) == "pbr"
    validate_audio_renderer(args, canonical)
    cfg = _load_task_cfg(canonical)
    cfg.scene.num_envs = num_envs
    cfg.sim.render_interval = cfg.decimation
    use_default_scenery = (
        str(args.renderer) == "newton_warp"
        and str(args.scenery) == "lab-real2sim"
    )
    cfg.scenery = "" if use_default_scenery else str(args.scenery)
    cfg.robot = str(args.robot)
    cfg.sensors.renderer = str(args.renderer)
    cfg.sensors.modalities = ("rgb",)
    cfg.sensors.record_samples = True
    cfg.sensors.force_observe = True
    cfg.sensors.depth_profile = str(args.depth_profile)
    cfg.sensors.pad_coupling = PAD_COUPLING_PROXY
    _configure_sensors(args, cfg, lab_real2sim_entries, pbr=pbr)
    return cfg


def _load_task_cfg(canonical: str) -> Any:
    from sensetwin.envs.registry import load_cfg
    from sensetwin.envs.sim2real_bench.benchmark_config import (
        BenchmarkEnvCfg,
    )

    cfg = load_cfg(canonical)()
    if isinstance(cfg, BenchmarkEnvCfg):
        raise ValueError(
            f"{canonical} is a Bench task; collect it with "
            f"`python scripts/bench.py collect {canonical}`."
        )
    return cfg


def _configure_sensors(args: argparse.Namespace, cfg: Any, factory: Any,
def _ensure_pbr_contacts(args: argparse.Namespace, cfg: Any) -> None:
    from sensetwin.envs.automatic_contact_cfg import AutomaticContactCfg

    if cfg.sensors.automatic_contacts is None:
        cfg.sensors.automatic_contacts = AutomaticContactCfg()
    contacts = cfg.sensors.automatic_contacts
    contacts.capture_substeps = bool(getattr(args, "substep_forces", False))
    contacts.substep_force_capacity = int(
        getattr(args, "substep_force_capacity", 262144))
    if contacts.substep_force_capacity <= 0:
        raise ValueError("--substep-force-capacity must be positive")


                       *, pbr: bool) -> None:
    task_audio = cfg.sensors.audio_entries() if pbr else ()
    cfg.sensors.entries = (
        *_sensor_entries(args, factory, include_audio=not pbr),
        *task_audio,
    )
    if pbr:
        _ensure_pbr_contacts(args, cfg)
        _configure_pbr_horizon(args, cfg)


def _configure_pbr_horizon(args: argparse.Namespace, cfg: Any) -> None:
    """Keep evidence updates while deferring reset to the wave boundary."""
    steps = int(getattr(args, "max_steps", 0) or 0)
    control_dt = float(cfg.sim.dt) * float(cfg.decimation)
    cfg.episode.length_s = max(
        float(cfg.episode.length_s), steps * control_dt + 1.0)
    success = cfg.terminations.success
    if success is None or success.func is None:
        return
    update_evidence = success.func

    @wraps(update_evidence)
    def update_without_termination(env, out, **params):
        update_evidence(env, out, **params)
        out.zero_()

    success.func = update_without_termination


def _sensor_entries(
    args: argparse.Namespace,
    factory: Any,
    *,
    include_audio: bool,
) -> Any:
    return factory(
        robot=str(args.robot),
        renderer=str(args.renderer),
        width=int(args.width),
        height=int(args.height),
        include_wrist=not args.no_wrist,
        include_second_scene=not args.no_second_scene,
        include_tactile=not args.no_tactile,
        include_audio=include_audio,
        tactile_renderer="vbts",
        tactile_width=int(args.tactile_width),
        tactile_height=int(args.tactile_height),
        audio_material=str(args.audio_material),
        audio_mechanism=str(args.audio_mechanism),
        audio_prompt=str(args.audio_prompt),
    )


def _sensor_specs(
    env: Any,
    args: argparse.Namespace,
) -> dict[str, dict[str, Any]]:
    from sensetwin.envs.sensed import sensed_specs

    modalities = (
        ("rgb", "depth", "pointcloud")
        if getattr(args, "export_per_view_pc", False)
        else ("rgb", "depth")
    )
    return sensed_specs(env, modalities=modalities)


def _state_groups(env: Any) -> tuple[str, ...]:
    return tuple(
        group.name
        for group in env.spec.observations.groups
        if str(getattr(group.kind, "value", group.kind)) == "state"
    )


def _episode_recorder(
    env: Any,
    args: argparse.Namespace,
    fps: float,
    state_groups: tuple[str, ...],
) -> Any:
    from sensetwin.robots.profiles import robot_profile
    from sensetwin.runtime.record import EpisodeRecorder

    profile = robot_profile(str(args.robot))
    try:
        return EpisodeRecorder(
            env,
            fps=fps,
            task=str(args.task),
            robot_name=str(args.robot),
            record_ee=False,
            tool_bodies=profile.finger_bodies,
            orientation_body=profile.hand_body,
            observe_groups=state_groups,
            record_scene=False,
        )
    except Exception:
        return EpisodeRecorder(
            env,
            fps=fps,
            task=str(args.task),
            robot_name=str(args.robot),
            record_ee=False,
            observe_groups=state_groups,
            record_scene=False,
        )

def _controller(args: argparse.Namespace, env: Any = None) -> Any:
    from sensetwin.envs.controllers import build_controller

    if args.controller == "uniform_push":
        from sensetwin.envs.controllers.uniform_push import (
            UniformPushController,
        )
        return UniformPushController()
    return build_controller(str(args.controller), int(args.seed))

def _trial_plan(
    args: argparse.Namespace,
    num_envs: int,
    target_eps: int,
) -> Any:
    from sensetwin.runtime.trials import TrialPlan

    waves = (target_eps + num_envs - 1) // num_envs + 2
    successes = target_eps if args.only_success else None
    return TrialPlan(
        int(args.seed),
        trials=max(3, waves) * num_envs,
        successes=successes,
    )
