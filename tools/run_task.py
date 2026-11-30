"""Run a task: build the environment, drive it with a controller, log the episodes.

This is the framework's smallest complete loop - the thing every later mode (collect, train, eval) is a variation of::

    python tools/run_task.py --mode smoke  --controller zero     --num-envs 4 --episodes 2
    python tools/run_task.py --mode eval   --controller teleport --num-envs 8 --episodes 8
    python tools/run_task.py --task-config examples/configs/move-cup.yml --episodes 4
    python tools/run_task.py --checkpoint runs/<task>/<train-run>/policy.pt --num-envs 16 --episodes 16
    python tools/run_task.py --list

Everything it writes lands in a run directory (see :mod:`logger.run`): the resolved config, the settings the config
file named (when there is one), the task spec manifest, the verified asset state, one JSON line per finished episode,
an aggregate summary, and the run's **recording** — one ``.rrd`` holding every control step, every episode and, when the
task has cameras, what they saw (see :mod:`recording` and ``docs/11-recording``). The exit code is ``0`` when the
requested number of episodes finished, ``2`` on a missing asset, ``3`` on a usage error, ``1`` otherwise.

With ``--export`` the same loop writes training datasets beside the run as well: one directory per (space,
representation, format) combination, plus ``datasets.json`` indexing them. See :mod:`export` and ``docs/10-export``.
What the rows hold is the robot's state, the commanded target, the tool poses and the task's own observation groups -
every state group its config declares, so a dataset carries the surface the task was written as; the recording holds the
same rows, which is what lets a dataset be derived from the file later instead of only from the run that wrote it.

With ``--checkpoint`` the loop is the *evaluation* stage: the checkpoint is loaded onto this environment's spec hash and
group list (a mismatch is refused, not warned about), wrapped in a
:class:`~policy.adapter.ModelController`, and stepped exactly like a controller. ``--mode`` then defaults to ``eval``
and the action source is ``model``. The stage before it is :mod:`tools.train_task`, which reads what a ``--export``
run wrote; the three together are the collect-train-eval loop, and each one's record names the one before it.

**A run is a sequence of trials, and a trial is a seed** (:mod:`runtime.trials`). ``--seed S`` is the seed of the first
trial: trial ``i`` is seeded ``S + i``, so a trial number means the same layout in every run that reaches it — which is
what lets an evaluation be run on the layouts a collection taught on, and what makes ``(seed, outcome)`` identify a
trial anywhere it is written down. Every mode runs ``--episodes`` trials, one seed each, which is what an evaluation
means by a hundred rounds (seeds ``S'`` .. ``S' + 99``); a collection may also ask to stop early, so ``--mode collect
--successes 50 --episodes 200`` is "fifty demonstrations out of at most two hundred attempts" and its summary says how
many trials they cost. Every trial is opened by its own reset, and each environment runs one trial per **wave** — the
trials in flight together. A controller that cannot be restarted per environment (the scripted expert is one schedule
shared by the whole batch) gets its waves as barriers, with the schedule restarted between them; an episode an
environment runs outside its trial, which it recycles into the moment it finishes, is discarded rather than counted. So
a run's episodes are its trials, each recording its seed, and ``tools/video_from_recording.py`` names the videos after
them (``docs/07-visualization`` §8).

**A run that is about what a model sees keeps it.** Every mode writes its recording; ``--mode collect`` and ``--mode
eval`` also keep the task's own camera frames in it — one per declared view per control step, at the control rate,
stored as JPEG (``--video-encoding raw`` for the renderer's own bytes; ``docs/11-recording`` §4). ``--mode smoke``
does not keep frames, because it is the loop that proves the environment steps rather than the one that produces data,
and ``--video`` / ``--no-video`` says which is wanted explicitly. The views are the task config's own sensor entries
(``tasks.cfg.SensorsCfg``), so a run records exactly the cameras its task declared and a task that declares no camera
entry keeps no frames. The mp4s are gone from the run on purpose: a video is what a *person* wants, and
:mod:`tools.video_from_recording` writes them from the file, on demand, with no simulator.

**Observing a camera is a separate switch from recording one.** ``--camera-observe VIEW`` makes that view's frames an
observation group (``tasks.spec.CAMERA_GROUP``), which is the input a checkpoint reads when its model file names that
view; a declared camera that is only recorded costs the render and not the observation (``docs/02-tasks`` §3.5). The
frames are read *before* each step and written against the row the step logs, so a dataset's pictures belong to the
states beside them rather than to the next step's — see the loop below.

**``--no-camera`` builds no camera at all**, which is what makes a collection cheap enough to run once for many looks.
``--no-video`` stops the frames being *stored* while every declared view still renders on the step that reads it, so it
saves the file and not the work; ``--no-camera`` drops the camera kind from the sensor block, so the run pays for
neither the render nor the copy and the views it declared are recorded in the run's identity for a drawing pass to
rebuild. The trajectory is what such a collection is — where every body was is recorded per step (``scene/<body>/pose``,
``docs/11-recording`` §9) — and a drawing pass rebuilds the views and renders the frames again with no physics, on any
machine with the same scene (``tools/replay_render.py``). A run that declines its cameras records them as *declared* in
its identity, because a drawing cannot rebuild a view the run did not name (``docs/02-tasks`` §12).

A run with neither task selector loads ``examples/configs/move-cup-factory.yml``: the factory room, wood-PBR workbench
and two OVRTX cameras. An explicit selector replaces that sheet entirely (``docs/02-tasks`` §6).
A task is named either by a registered id (``--task``) or by a **config file** (``--task-config``), which names its own
task and the settings to change; see :mod:`tasks.config_file`. The two are mutually exclusive, so a run cannot disagree
with itself about which task it is.

**The cameras of that config have their own file** (``--sensor-config``), because it is the one statement a collection
and an evaluation of the same study share: which of the sensors the task defines this run carries, and what each is for
— built and observed, or built and recorded only (:mod:`hardware.sensors.views`). The sensors themselves, params
included, are the task config's. The file is mutually exclusive with the three ``--camera-*`` flags, and a field it
states that a ``--task-config`` file states too is refused rather than ordered — one setting has one home. A run that
names neither keeps the task config's own sensor entries, and a flag writes only the field it states.

The controller names are deliberately blunt about what they prove: ``zero`` proves the environment steps, ``random``
proves actions reach the physics, and ``teleport`` forces the success condition to prove the *success, evaluation and
logging* path - it does not demonstrate manipulation (see :mod:`control.scripted`). A model is not one of these names:
it is reached by building one and wrapping it, which is what ``--checkpoint`` does.

**What lives where.** This file is the tool's face: ``main`` below keeps the stages of a run in their order and calls
each one, and the siblings beside it hold them by subject - ``tools/run_task_args`` the parser and what the arguments
and the sheets resolve to, ``tools/run_task_cameras`` the camera half, ``tools/run_task_recording`` what a recording
keeps, ``tools/run_task_trials`` the trial plan and the lines it reports, ``tools/run_task_export`` the datasets,
``tools/run_task_setup`` the run's own identity, directory, dependencies, instance and warnings, and
``tools/run_task_loop`` the build, the action source and the wave loop itself. Every name that was importable from
here before the split still is: it is re-exported below.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deps.app import ensure, host_run  # noqa: E402

# **The app half of the seam, and it runs before the stack is imported.** A run whose backend is Isaac Sim's has to be
# *inside* that application before ``isaaclab`` (and through it ``pxr``) is imported, which is Kit's own rule rather
# than this tool's — and the app's interpreter is the release's own, so being inside it is a restart rather than an
# import. Both halves are one call each: this one launches the app when this process is the restarted one, and the
# ``ensure`` at the top of ``main`` decides whether a restart is needed at all.
# A run that names neither RTX path pays for two environment reads and nothing else (``deps.app``).
host_run(__file__, sys.argv[1:])

import assets  # noqa: E402

from deps.session import capability_scope  # noqa: E402

from hardware.sensors.renderers import APP_BACKED_RENDERERS  # noqa: E402
from logger import MetricsRecorder  # noqa: E402
from recording import RunRecorder  # noqa: E402
from tools.run_task_args import PRIMARY_TASK, parser, read_checkpoint, read_task_sheet, resolve_arguments  # noqa: E402
from tools.run_task_cameras import (  # noqa: E402
    apply_camera_lens_flags,
    declared_cameras,
    parse_angle,
    parse_camera_flag,
    read_sensor_sheet,
    refuse_camera_video,
    report_lens_limits,
    resolve_cameras,
    resolve_run_cameras,
    state_observed,
    state_only,
)
from tools.run_task_export import (  # noqa: E402
    export_datasets,
    export_settings,
    read_export_file,
    write_datasets,
)
from tools.run_task_loop import (  # noqa: E402
    build_scene,
    open_controller,
    report_run,
    run_waves,
    scene_sensors,
)
from tools.run_task_recording import (  # noqa: E402
    DIAGNOSTIC_MODES,
    FRAME_MODES,
    NONE_WORD,
    control_rate,
    diagnostics_for,
    finish_recording,
    frame_scope,
    frame_worlds,
    open_recording,
    recording_line,
    records_frames,
    refuse_frames,
    start_recording,
    state_groups,
)
from tools.run_task_setup import (  # noqa: E402
    apply_instance,
    assets_report,
    boot_run_deps,
    open_run_dir,
    run_identity,
    scene_warnings,
    viewer_address,
    write_run_record,
)
from tools.run_task_trials import (  # noqa: E402
    incomplete_line,
    open_trials,
    run_exit_code,
    trial_budget,
    trial_line,
    trial_plan_for,
)

PLAY_TASK = "OSL-MoveCup-Franka-Warp-Play-v0"


@capability_scope()
def main(argv: list[str] | None = None) -> int:
    """Runs the loop.

    Args:
        argv: Command line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code.

    """
    args = parser(__doc__.splitlines()[0]).parse_args(argv)

    # **The one statement a run's arguments make about which application hosts it**, and it comes first because a task
    # config resolves its renderer *while it is being built* — so a run that draws with Isaac Sim's RTX backend has to
    # be started again inside that app before the config exists at all, not after. Both the decision (which file names
    # which backend) and the restart belong to `deps.app`; this is the call that makes them happen, one line, and it is
    # a no-op for every run that names a wheel-backed backend.
    ensure(sys.argv[1:], renderers=APP_BACKED_RENDERERS, script=__file__)

    resolved = resolve_arguments(args)
    if isinstance(resolved, int):
        return resolved
    mode, controller_name, trials = resolved

    checkpoint_payload = read_checkpoint(args)
    if isinstance(checkpoint_payload, int):
        return checkpoint_payload

    export_file = None
    if args.export_config is not None or args.export:
        export_file = read_export_file(args)
        if isinstance(export_file, int):
            return export_file

    sheet = read_task_sheet(args)
    if isinstance(sheet, int):
        return sheet
    config_file, cfg, task_id = sheet

    sensor_file = read_sensor_sheet(args, config_file)
    if isinstance(sensor_file, int):
        return sensor_file

    cameras = resolve_run_cameras(cfg, sensor_file, args)
    if isinstance(cameras, int):
        return cameras
    camera_views, camera_lenses = cameras

    report_lens_limits(camera_lenses)

    declared_views, declared_observe, built_views = declared_cameras(camera_views, cfg, args)
    keep_frames = records_frames(mode, args.video)
    refusal = refuse_camera_video(args)
    if refusal is not None:
        return refusal

    scope = frame_scope(cfg, args, mode, checkpoint_payload)
    if isinstance(scope, int):
        return scope
    video_fps, video_env, frame_envs, diagnostics = scope

    info = run_identity(
        args, controller_name, cfg, declared_observe, built_views, keep_frames, video_fps, video_env, frame_envs,
        diagnostics, declared_views, config_file, sensor_file, task_id, mode,
    )

    opened = open_run_dir(args, info)
    if isinstance(opened, int):
        return opened
    report, run, recorded = opened

    refusal = boot_run_deps(args, built_views, cfg, run)
    if refusal is not None:
        return refusal

    instance = apply_instance(args, cfg, task_id, run, recorded)
    if isinstance(instance, int):
        return instance
    # **The task's arm is the run's arm, and no controller chooses it.** This used to set `robot_scripted_pd` for the
    # scripted expert, which was two things at once: the stiff differential-IK gains the expert was tuned on *and* a
    # weightless body. Every collection was therefore a recording of a plant no policy is evaluated on — measured, the
    # same expert placed the cube in 8 of 8 layouts on the compensated arm and 0 of 8 on the arm a policy met — and the
    # task declares its own arm now (`tasks.cfg.robot_high_pd`), for every controller, so a collection and an
    # evaluation cannot disagree about it. The expert needs no special case: it models the load itself
    # (`hardware.robots.gravity`), and a weightless arm is a diagnostic a config file asks for.

    refusal = scene_warnings(args, task_id, controller_name, cfg, trials, run)
    if refusal is not None:
        return refusal

    refusal = refuse_frames(args, camera_views, task_id, run, keep_frames, video_env)
    if refusal is not None:
        return refusal

    write_run_record(run, cfg, instance, report, config_file, task_id, args)
    url = viewer_address(args, cfg, recorded)

    env = None
    recorder = MetricsRecorder(expected_episodes=args.episodes)
    recording: RunRecorder | None = None
    exit_code = 0
    try:
        env = build_scene(task_id, cfg, run, args, url, recorded)
        video_sensors = scene_sensors(keep_frames, built_views, cfg, env)

        controller = open_controller(controller_name, args, env, run, checkpoint_payload)
        if isinstance(controller, int):
            return controller

        opened = open_recording(
            args, env, cfg, run, controller, diagnostics, video_env, built_views, keep_frames, camera_lenses,
            frame_envs, info,
        )
        if isinstance(opened, int):
            return opened
        exporter, analysis, recording, spaces, representations = opened

        start_recording(recording, exporter, run, env, cfg, camera_views, frame_envs, video_env, args, analysis)

        steps, elapsed, waves, off_trial = run_waves(
            controller, args, trials, env, exporter, video_sensors, recording, analysis, recorder, run,
        )
        report_run(recorder, steps, elapsed, controller_name, task_id, trials, waves, off_trial, run)
        manifest = finish_recording(recording, run)
        if args.export:
            write_datasets(run, recording, spaces, representations, args)
        exit_code = run_exit_code(trials, args)
    except assets.AssetCacheError as exc:
        run.close({"error": str(exc)})
        print(f"asset cache problem: {exc}", file=sys.stderr)
        return 2
    except BaseException as exc:  # noqa: BLE001 - a failed run must still leave a readable directory
        run.close({"error": f"{type(exc).__name__}: {exc}"})
        raise
    finally:
        if recording is not None and not recording.closed:
            # A run that failed halfway still recorded what happened up to that point, and a recording whose last second
            # is missing is worth more than one that was never finished at all - so it is closed here, and a failure to
            # finish it must not replace the failure that got us here.
            try:
                manifest = recording.close()
                run.write_json("recording.json", manifest)
                print(f"[run] {recording_line(manifest)}", file=sys.stderr)
            except Exception as exc:  # noqa: BLE001 - the run's own failure is the one worth raising
                print(f"[run] could not finish the recording: {type(exc).__name__}: {exc}", file=sys.stderr)
        if env is not None:
            env.close()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
