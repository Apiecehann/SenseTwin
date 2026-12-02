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
from sensetwin.sim.logger import EpisodeRecord, MetricsRecorder, RunDir
from sensetwin.learning.policies import (
    CheckpointMismatch,
    ModelController,
    default_execute_steps,
    load_policy,
)
from sensetwin.learning.recording import RunRecorder
from sensetwin.sim.runtime.diagnostics import Diagnostics
from sensetwin.sim.runtime.trials import TrialPlan
from sensetwin.envs.registry import load_env
from sensetwin.envs.runner.run_task_trials import open_trials, trial_line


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
    frame is its **own** renderer's picture (`hardware.sensors.kinds`). Which of the two a view is comes from the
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


def open_controller(
    controller_name: str,
    args: argparse.Namespace,
    env: Any,
    run: RunDir,
    checkpoint_payload: Any,
) -> Any:
    controller = build_controller(controller_name, args.seed) if not args.checkpoint else None
    if args.checkpoint:
        # Loaded *after* the environment, because the gate needs the environment's own spec hash: the observation
        # terms, the success predicate and the MDP are all in that hash, so a checkpoint recorded against another
        # one is a checkpoint for a different task. `--policy-groups` defaults to what the checkpoint records, and
        # the cameras are the environment's own observation — the model's own list has to be a *selection from*
        # them, because the run a checkpoint is evaluated in is made from the collection it was trained on and may
        # observe more views than the model reads; `ModelController` picks the model's own out of the group by name.
        observed = env.spec.observations.camera()
        try:
            model = load_policy(
                args.checkpoint,
                device=args.device,
                spec_hash=env.spec.spec_hash(),
                groups=args.policy_groups or None,
                cameras=() if observed is None else tuple(observed.terms),
            )
        except CheckpointMismatch as exc:
            run.close({"error": str(exc)})
            print(f"[run] refusing the checkpoint: {exc}", file=sys.stderr)
            return 3
        if (
            args.chunk_execute_steps is not None
            and args.chunk_execute_steps > int(model.chunk_size)
        ):
            message = (
                f"--chunk-execute-steps {args.chunk_execute_steps} exceeds "
                f"the model chunk {model.chunk_size}"
            )
            run.close({"error": message})
            print(f"[run] refusing the checkpoint: {message}", file=sys.stderr)
            return 3
        controller = ModelController(
            model,
            groups=model.groups,
            execute_steps=args.chunk_execute_steps,
        )
        prediction_steps = int(model.chunk_size)
        execution_steps = int(
            args.chunk_execute_steps
            if args.chunk_execute_steps is not None
            else default_execute_steps(prediction_steps)
        )
        payload = checkpoint_payload or {}
        run.write_json(
            "policy.json",
            {
                "checkpoint": str(args.checkpoint),
                "model": payload.get("model"),
                "config": payload.get("config"),
                "identity": payload.get("identity"),
                "groups": list(model.groups),
                "observation_names": list(model.observation_names),
                "action_names": list(model.action_names),
                "chunk_execution": {
                    "policy": controller.execution_policy,
                    "prediction_steps": prediction_steps,
                    "execution_steps": execution_steps,
                    "uses_default_execute_steps": (
                        args.chunk_execute_steps is None
                    ),
                },
                "dataset": payload.get("dataset"),
                "training": payload.get("training"),
            },
        )
        training = payload.get("training") or {}
        print(
            f"[run] policy {args.checkpoint}: {model.config.observation_dim} observation channels from "
            f"{list(model.groups)}, chunk {prediction_steps}, "
            f"execute {execution_steps}, {payload.get('model')} "
            f"trained to epoch {training.get('best_epoch', '?')} "
            f"(best validation loss {training.get('best_validation_loss', '?')})"
            + (
                f", reading frames of {list(model.cameras)}"
                + (
                    f" out of the {len(observed.terms)} this run observes"
                    if observed is not None and len(observed.terms) > len(model.cameras)
                    else ""
                )
                if model.cameras
                else ""
            )
        )
    controller.reset()
    return controller


def run_waves(
    controller: Any,
    args: argparse.Namespace,
    trials: TrialPlan,
    env: Any,
    exporter: Any,
    video_sensors: dict[str, Any],
    recording: RunRecorder,
    analysis: Diagnostics,
    recorder: MetricsRecorder,
    run: RunDir,
) -> tuple[int, float, int, int]:
    steps = 0
    start = time.perf_counter()
    from sensetwin.sim.runtime.profiling import LoopProfile
    profile = LoopProfile(env.cfg.sim.dt * env.cfg.decimation)
    # Row 0's pad pictures, read here for the same reason the cameras' first frames are read before the first step:
    # they are of the state the run starts in. Every row after it takes its own from the read below the step.
    pending_pads = (
        {view: read(sensor) for view, (read, sensor, kind) in video_sensors.items() if kind != "camera"}
        if video_sensors
        else {}
    )
    # Which trial each environment is running, and the two facts the loop is built on. A wave is one trial per
    # environment; `barrier` is whether the next wave may open before the last one has closed, which it may not for
    # a controller whose state is one schedule shared by the whole batch (`control.base.resets_per_environment`).
    running: dict[int, int] = {}
    off_trial = 0
    waves = 0
    barrier = not resets_per_environment(controller)
    while steps < args.max_steps and not trials.done:
        pairs = trials.assign(num_envs=args.num_envs, running=running, barrier=barrier)
        if pairs:
            if waves and barrier:
                # A wave boundary is the one place the scripted expert can be restarted: its phase index is the
                # batch's, so a second trial in an environment would replay the schedule's last phase (measured: 0
                # of the next 32 episodes succeeded; `runtime.instance.SimInstance.reuse_warnings`).
                controller.reset()
            off_trial += open_trials(env, exporter, pairs, seed_of=trials.seed_of)
            for env_id, trial in pairs:
                running[env_id] = trial
            waves += 1
        profile.interval('loop_and_reset')
        actions = controller.act(env)
        profile.interval('controller')
        profile.phase(getattr(controller, 'last_phase', type(controller).__name__))
        exporter.before_step(env)
        # The frames are read **before** the step and written after it, which is the one ordering that pairs them
        # with the row's own state. A row holds the state the step started from and the action applied at it, and
        # the frame a policy sees for that state is the one rendered *before* the step — the previous step's render,
        # or the reset-time one at the very first step. Reading after the step instead attaches the next state's
        # frame to this row, which is a dataset whose pictures lead their states by one control step: invisible in
        # the numbers and a policy that has learned to act on where the object is about to be.
        frames = (
            {view: read(sensor) for view, (read, sensor, kind) in video_sensors.items() if kind == "camera"}
            if video_sensors
            else None
        )
        from sensetwin.envs.sensed import read_sensed
        sensed = read_sensed(env, recording.schema.sensors) if recording.schema.sensors else None
        profile.interval('input_acquisition')
        if video_sensors:
            frames = {**(frames or {}), **pending_pads}
        env.step(actions)
        profile.interval('environment_step')
        exporter.after_step(env, actions)
        if sensed is not None:
            recording.log_sensed(sensed)
        if video_sensors:
            # **A pad's picture is read after the step and written with the next row.** Its read is a ray cast and a
            # host copy per environment, and a pad read taken *before* `env.step` changes what the step does: measured
            # on the shipped cube sheet at seed 3, the same run is **230** control steps and a return of **20.546**
            # with the read after the step and **258** and **24.372** with it before (the joints part at row 6), while
            # a run that keeps no pad frame at all is the first of those. The state it is read in is the state of the
            # *next* row, which is exactly the state the cameras' frames are read in — before the next step — so the
            # two are one row's pictures rather than two rows'.
            pending_pads = {
                view: read(sensor) for view, (read, sensor, kind) in video_sensors.items() if kind != "camera"
            }
        if frames:
            # Writing after the step is what keeps a step one row: this attaches the frames to the row
            # `exporter.after_step` just logged, and reading a camera is what makes the renderer run, which a CUDA
            # graph cannot capture.
            recording.log_cameras(frames)
        if analysis:
            # After the step and after the action source has run, so the force is the contact the step resolved and
            # the plan is the chunk this step's action came out of.
            recording.log_diagnostics(analysis.read())
        profile.interval('archive_and_diagnostics')
        steps += 1
        finished_ids: list[int] = []
        for finished in env.drain_episodes():
            env_id = int(finished.pop("env_id"))
            finished_ids.append(env_id)
            trial = running.pop(env_id, None)
            if trial is None:
                # This environment finished the episode it recycled into after its own trial closed. It is not a
                # trial, so it is dropped rather than counted: a run's episodes are its trials, and a counted
                # recycling is how a wave of 64 environments reports 64 episodes that are not 64 layouts.
                exporter.discard(env_id)
                off_trial += 1
                continue
            episode = exporter.close(
                env_id,
                success=bool(finished["success"]),
                # The trial and its seed go into the recording's own episode line, which is what lets a video be
                # named after the trial it shows without anyone having to remember which run wrote it
                # (tools/video_from_recording.py). `terminated` travels with them because it is what separates an
                # episode that ran out of time from one that ended early, which is the difference between `failed`
                # and `error` in a gallery (`visualization.gallery.outcome_of`). `success` is *not* in here: the
                # closing line counts that field itself, and an extra may not name one of the four it counts.
                extra={
                    "steps": int(finished["steps"]),
                    "total_return": float(finished["total_return"]),
                    "first_success_step": int(finished["first_success_step"]),
                    "terminated": bool(finished["terminated"]),
                    "truncated": bool(finished["truncated"]),
                    "trial": trial,
                    "seed": trials.seed_of(trial),
                },
            )
            # The environment's own step counter and the number of snapshots taken must agree: they are counted in
            # different places, so a disagreement is a recording that is off by a step somewhere rather than a
            # rounding difference, and a dataset whose actions lag its states by one step is the kind of error
            # nothing downstream can see.
            if episode is not None and episode.length != int(finished["steps"]):
                print(
                    f"[run] WARNING: env {env_id} recorded {episode.length} steps but the episode counted "
                    f"{int(finished['steps'])}; the recording and the physics disagree about this episode",
                    file=sys.stderr,
                )
            record = EpisodeRecord(
                env_id=env_id,
                episode=recorder.next_episode_index(env_id),
                extra={"trial": trial, "seed": trials.seed_of(trial)},
                **finished,
            )
            recorder.add(record)
            run.append_metrics(record.to_json_dict())
            trials.report(trial, record.success)
            if len(recorder.records) % max(1, args.print_every) == 0:
                print(
                    f"[run] episode {len(recorder.records):4d} env={record.env_id:3d} "
                    f"steps={record.steps:4d} return={record.total_return:9.3f} success={record.success} "
                    f"seed={trials.seed_of(trial)} trial={trial}"
                )
        if finished_ids and getattr(controller, "resets_per_environment", False):
            # The environments that ended an episode were reset *inside* the step, so a controller with
            # per-environment state has stale state for exactly those. A model policy's chunk is the case that
            # matters: without this it replays the rows of a plan computed before the reset for up to a whole chunk
            # of the new episode. A controller that can only restart wholesale - the scripted expert's phase plan -
            # says so by leaving `resets_per_environment` unset, because restarting it for one finished environment
            # would restart every other environment's phases mid-episode; see :mod:`control.base`.
            controller.reset(finished_ids)
    profile.interval('loop_and_reset')
    run.write_json('timing.json', profile.summary())
    elapsed = time.perf_counter() - start
    return steps, elapsed, waves, off_trial


def report_run(
    recorder: MetricsRecorder,
    steps: int,
    elapsed: float,
    controller_name: str,
    task_id: str,
    trials: TrialPlan,
    waves: int,
    off_trial: int,
    run: RunDir,
) -> None:
    summary = recorder.summary()
    payload = summary.to_json_dict()
    payload.update(
        {
            "steps": steps,
            "wall_s": round(elapsed, 3),
            "steps_per_s": round(steps / elapsed, 2) if elapsed > 0 else None,
            "controller": controller_name,
            "task_id": task_id,
            # A collection is complete when it has its successes and not when it has run its trials; an evaluation
            # is complete when every seed it was given has reported.
            "complete": trials.complete,
            "trials": trials.summary(),
            "waves": waves,
            "off_trial_episodes": off_trial,
        }
    )
    run.close(payload)
    print(f"[run] {steps} steps in {elapsed:.1f}s ({payload['steps_per_s']} steps/s)")
    print(f"[run] {summary.format_line()}")
    print(f"[run] {trial_line(trials, waves=waves, off_trial=off_trial)}")
