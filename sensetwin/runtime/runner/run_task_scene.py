"""The loop: build the scene, load the action source, open the recording and step until the trials are done.

This is the part of the tool that is a run rather than a decision about one — the environment is built here, the
controller (or the checkpoint's policy) is wrapped here, and the wave loop below is the whole of what a run does per
step. It sits beside the tool because the tool's ``main`` keeps the sequence of its stages and calls each one.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any

from sensetwin.envs.controllers import build_controller, resets_per_environment
from sensetwin.sensors.kinds import sensor_kind
from sensetwin.runtime.runlog import EpisodeRecord, MetricsRecorder, RunDir
from sensetwin.learning.policies import (
    CheckpointMismatch,
    ModelController,
    default_execute_steps,
    load_policy,
)
from sensetwin.learning.recording import RunRecorder
from sensetwin.runtime.diagnostics import Diagnostics
from sensetwin.runtime.trials import TrialPlan
from sensetwin.envs.registry import load_env
from sensetwin.runtime.runner.run_task_trials import open_trials, trial_line




def build_scene(
    task_id: str,
    cfg: Any,
    run: RunDir,
    args: argparse.Namespace,
    url: str | None,
    recorded: Any,
) -> Any:
    # Through the registry, so this runner can drive any registered task rather than the one it was written for.
    env = load_env(task_id)(cfg)
    run.write_json('config.json',env.cfg.to_dict())
    # manifest_json() returns a JSON *string*; parse it so spec.json holds an object rather than a quoted blob.
    run.write_json("spec.json", json.loads(env.spec.manifest_json()))
    print(f"[run] spec hash {env.spec.spec_hash()}  obs_groups={env.observation_manager.group_obs_dim}")

    # Prove the viewer registered, rather than inferring it from the absence of a crash. Configuring a visualizer
    # can be *logged and skipped* upstream, and a skipped one draws nothing while the run still exits 0 — so the
    # resolved set and `is_rendering` (the flag the warp env reads once per step to decide whether to call
    # `sim.render()` at all) are written into the run directory. See docs/07-visualization §3, §4.
    resolved_viewers = list(env.sim.resolve_visualizer_types())
    rendering = bool(env.sim.is_rendering)
    print(f"[run] renderers={resolved_viewers or 'none'} is_rendering={rendering}")
    if args.view != "none" and args.view not in resolved_viewers:
        print(
            f"[run] WARNING: '{args.view}' was requested but did not register, so nothing is being drawn. "
            f"Resolved: {resolved_viewers or 'none'}.",
            file=sys.stderr,
        )
    run.write_json(
        "view.json",
        {
            "requested": args.view,
            "resolved": resolved_viewers,
            "is_rendering": rendering,
            "url": url,
            "recorded_to": str(recorded) if args.view == "rerun" else None,
            "visible_envs": args.view_envs if args.view != "none" else 0,
        },
    )
    return env

def scene_sensors(keep_frames: bool, built_views: tuple[str, ...], cfg: Any, env: Any) -> dict[str, Any]:
    """Returns each view as ``(the read that draws its frame, the sensor the scene built for it)``.

    The sensors are the task's own, built by its config; the runner only resolves each *name* to the entity the scene
    built it as and to the read that produces its frame, through the one row that holds both — a camera's entity is
    ``camera_<name>`` and its frame is the tier's read of a rendered one, and a pad's is ``tactile_<name>`` and its
    frame is its **own** renderer's picture (`sensetwin.sensors.kinds`). Which of the two a view is comes from the
    config's own entry and never from a prefix guessed here, which is what lets a run record a pad's picture whatever
    its cameras are drawn by.
    """
    if not keep_frames or not built_views:
        return {}
    sensors = getattr(cfg, "sensors", None)
    found: dict[str, Any] = {}
    for view in built_views:
        kind = sensor_kind(sensors.entry(view).kind)
        found[view] = (kind.frames, env.scene[kind.field(view)], kind.name)
    return found
