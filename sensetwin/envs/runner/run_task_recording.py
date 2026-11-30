"""What a run's recording keeps: the frames, the diagnostics and the two lines that report it.

Every mode writes one recording, and the part that costs is what goes in it — one frame per declared view per control
step, and the analysis signals an evaluation reads back. This file holds the switches that decide that (the mode, the
``--video``/``--video-env``/``--diagnostics`` flags), the one-line report of a finished file, and the stage of the
tool's ``main`` that builds the recorder out of the scene it was handed.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from typing import Any

from sensetwin.learning.export import ActionRepresentation, ActionSpace
from sensetwin.sim.logger import RunDir, RunInfo
from sensetwin.learning.policies import model_diagnostics
from sensetwin.learning.recording import RecordingError, RunRecorder
from sensetwin.sim.runtime.diagnostics import DIAGNOSTIC_NAMES, MODEL_DIAGNOSTICS, Diagnostics
from sensetwin.sim.runtime.record import EpisodeRecorder

NONE_WORD = "none"
"""What a list-valued flag takes to mean "none at all" [-]: ``--diagnostics none``."""

FRAME_MODES: tuple[str, ...] = ("collect", "eval")
"""The modes that record the cameras' frames without being asked [-].

The two stages whose point is what a model sees: a collection is the demonstrations a policy is trained on and an
evaluation is the run a policy is judged by. ``smoke`` is the loop that proves the environment steps, and paying for a
render per control step there is paying for frames nobody asked a question about — so it records frames only when
``--video`` says so. Every mode still writes its recording; this decides whether frames are in it.
"""

DIAGNOSTIC_MODES: tuple[str, ...] = ("eval",)
"""The modes that read an analysis' own signals without being asked [-].

An evaluation is the run that gets taken apart afterwards — how hard the jaws pressed, what the model intended at the
step it failed — and a collection is demonstrations, where the same signals are three more numbers per step per channel
for nobody to read. ``--diagnostics`` asks for them anywhere; ``none`` turns them off.
"""


def records_frames(mode: str, requested: bool | None) -> bool:
    """Returns whether a run's recording carries what its cameras saw.

    Args:
        mode: The run's mode, one of ``smoke``/``eval``/``collect``.
        requested: What ``--video``/``--no-video`` said; ``None`` when neither was given.

    Returns:
        ``True`` when the run keeps camera frames.
    """
    return mode in FRAME_MODES if requested is None else bool(requested)


def frame_worlds(requested: str, num_envs: int) -> tuple[int, int]:
    """Returns which world a recording's diagnostics are of, and how many worlds' frames it holds.

    A camera is one tiled sensor over every environment, so *which* world is in the frames is a choice and not a cost —
    except in bytes, where every world is another frame per step. One world is the ordinary case; ``all`` is what a
    dataset needs, because a dataset's episodes come from every environment and LeRobot wants a video for each of them.

    Args:
        requested: What ``--video-env`` was given: an environment index, or ``all``.
        num_envs: Environments in the run [-].

    Returns:
        ``(env_index, frame_envs)``: the world a diagnostic scoped to the recording is of, and the number of worlds'
        frames each row holds.

    Raises:
        ValueError: If the value is neither an environment index nor ``all``. A *range* is checked later, after the run
            directory exists, because a refused run is still a run that happened and its record says what it was refused
            for — while a value that is not an index at all is a usage error before anything is created.
    """
    if str(requested).strip().lower() == "all":
        return 0, int(num_envs)
    try:
        index = int(requested)
    except (TypeError, ValueError):
        raise ValueError(
            f"--video-env {requested!r} is neither an environment index nor 'all', which is what asks for every "
            f"world's frames"
        ) from None
    if index < 0:
        raise ValueError(f"--video-env {index} is not an environment index; pass an index, or 'all'")
    return index, 1


def diagnostics_for(mode: str, requested: list[str] | None, *, model: str | None = None) -> tuple[str, ...]:
    """Returns the diagnostics a run should read.

    Args:
        mode: The run's mode, one of ``smoke``/``eval``/``collect``.
        requested: What ``--diagnostics`` was given, or ``None`` when it was not used. ``["none"]`` means none.
        model: The model the run's checkpoint holds, when it evaluates one, or ``None``. Only the *default* set reads it:
            a diagnostic only a model can answer (:data:`runtime.diagnostics.MODEL_DIAGNOSTICS`) is part of that set only
            if this model declares one. The controller's plan is defaulted only for checkpoint-backed runs.
            A default that no model in the run could produce would refuse to start
            (`runtime.diagnostics.Diagnostics`) rather than record the signals the run does have.

    Returns:
        Diagnostic names, in :data:`runtime.diagnostics.DIAGNOSTIC_NAMES` order.

    Raises:
        ValueError: If a name is not one this repository reads, naming the ones that are.
    """
    if requested is None:
        if mode not in DIAGNOSTIC_MODES:
            return ()
        capable = () if model is None else model_diagnostics(model)
        return tuple(
            name for name in DIAGNOSTIC_NAMES
            if name != "daily" and (name != "plan" or model is not None)
            and (name not in MODEL_DIAGNOSTICS or name in capable)
        )
    names = [name.strip() for entry in requested for name in entry.split(",") if name.strip()]
    if not names or names == [NONE_WORD]:
        return ()
    unknown = [name for name in names if name not in DIAGNOSTIC_NAMES]
    if unknown:
        raise ValueError(
            f"unknown diagnostic(s) {unknown}; this repository reads {list(DIAGNOSTIC_NAMES)} "
            f"(docs/11-recording §8)"
        )
    return tuple(name for name in DIAGNOSTIC_NAMES if name in names)


def recording_line(manifest: dict) -> str:
    """Returns the one-line report of a finished recording.

    Args:
        manifest: What :meth:`recording.RunRecorder.close` returned.

    Returns:
        The report, saying what was written, how big it is and how much of it an episode claimed.
    """
    # `frames` counts one frame per view per *recorded world* per step, so a run that kept every world's frames counts
    # all of them (`recording.recorder.RunRecorder.frames`). Naming the one world a diagnostic is scoped to while
    # counting every world's frames would report a number the file does not hold under that name.
    if not manifest["frames"]:
        frames = "no frames"
    else:
        worlds = int(manifest["frame_envs"])
        where = f"environment {manifest['env_index']}" if worlds == 1 else f"{worlds} environments"
        frames = f"{manifest['frames']} frame(s) of {where}"
    return (
        f"recording {manifest['file']}: {manifest['rows']} rows, {manifest['episodes']} episode(s) "
        f"({manifest['successes']} success), {frames}, {manifest['bytes'] / 1e6:.2f} MB "
        f"({manifest['frame_encoding']})"
    )


def state_groups(env: Any) -> tuple[str, ...]:
    """Returns the observation groups a recording carries: every **state** group the built task declares.

    The task config is where an observation surface is stated (`docs/02-tasks` §3), so a run records what its task
    declares rather than a list of its own: a study that wants a different surface states it in the config that defines
    the task. The camera group is not among these even when the run observes one — it is the sensor file's statement
    (`docs/04-hardware` §4) and its frames are recorded as frames, which is what a dataset takes them from.

    Args:
        env: The built environment, whose spec names the groups it publishes. An environment with no spec yields
            nothing, which is what a recording of it holds.

    Returns:
        The group names, in declared order [-]; empty for a task that declares no state group.
    """
    observations = getattr(getattr(env, "spec", None), "observations", None)
    if observations is None:
        return ()
    return tuple(str(group.name) for group in observations.state_groups())


def control_rate(cfg) -> float:
    """Returns the control rate a config runs at.

    Args:
        cfg: The task config.

    Returns:
        Control rate [Hz].
    """
    return 1.0 / (float(cfg.sim.dt) * int(cfg.decimation))


def frame_scope(
    cfg: Any, args: argparse.Namespace, mode: str, checkpoint_payload: Any
) -> tuple[float, int, int, tuple[str, ...]] | int:
    video_fps = control_rate(cfg)
    try:
        video_env, frame_envs = frame_worlds(args.video_env, args.num_envs)
        # The model the checkpoint holds is read off the file's own record, which is the half of the load that needs no
        # scene: whether this run's default diagnostics include one that only a model can answer is a fact about the
        # checkpoint (`policy.registry.model_diagnostics`, `policy.base.ModelPolicyBase.DIAGNOSTICS`).
        diagnostics = diagnostics_for(
            mode,
            args.diagnostics,
            model=None if checkpoint_payload is None else str(checkpoint_payload.get("model") or "act"),
        )
    except ValueError as exc:
        # Answerable from the arguments alone, so it costs a message rather than a scene build.
        print(f"{exc}", file=sys.stderr)
        return 3
    return video_fps, video_env, frame_envs, diagnostics


def refuse_frames(
    args: argparse.Namespace,
    camera_views: Sequence[str],
    task_id: str,
    run: RunDir,
    keep_frames: bool,
    video_env: int,
) -> int | None:
    # Frames are refused by *name* rather than discovered halfway through a scene: both of these are answerable from the
    # config and the arguments, and both are silent if they are not asked - `--video` on a task with no camera would
    # write a recording with no picture in it while the run still exits 0, and an environment index past the run's width
    # would otherwise be caught by the renderer's first frame as an index error after the scene is built.
    #
    # Only an *explicit* `--video` is refused: the default follows the mode, and a task that declares no camera view
    # should not fail a collection just because a collection is normally the mode that records frames.
    if args.video is True and not camera_views:
        refusal = (
            f"--video was asked for and {task_id} declares no camera view to record: its `sensors.entries` states no "
            "camera (see tasks.cfg.SensorsCfg)"
        )
        run.close({"error": refusal})
        print(f"[run] refusing the frames: {refusal}", file=sys.stderr)
        return 3
    if keep_frames and not 0 <= video_env < args.num_envs:
        refusal = (
            f"--video-env {video_env} is not one of this run's {args.num_envs} environment(s), so there is no world "
            f"whose frames could be kept; pass an index, or 'all'"
        )
        run.close({"error": refusal})
        print(f"[run] refusing the frames: {refusal}", file=sys.stderr)
        return 3
    return None


def open_recording(
    args: argparse.Namespace,
    env: Any,
    cfg: Any,
    run: RunDir,
    controller: Any,
    diagnostics: tuple[str, ...],
    video_env: int,
    built_views: Sequence[str],
    keep_frames: bool,
    camera_lenses: Mapping[str, Any],
    frame_envs: int,
    info: RunInfo,
) -> tuple[Any, Diagnostics, RunRecorder, list, list] | int:
    # The recording path. Every mode writes one recording; `--export` additionally writes datasets, and the two read
    # the same rows. The episode recorder is built *after* the environment, because it reads the robot's own joint
    # and body names off the built articulation instead of assuming them - and the recorder is built on top of it,
    # so the recording cannot hold a different idea of what a step's state was.
    #
    # Tool poses are on whenever a recording is being written, whatever `--export-space` says: a recording is read
    # later, by a conversion that may be asked for the End-Effector space, and an .rrd that cannot answer that would
    # have to be collected again. Measured at 4 envs x 45 steps, evaluating forward kinematics every control step
    # costs 0.9 % of the loop (docs/10-export §6a).
    exporter = None
    spaces = [ActionSpace(name) for name in (args.export_space or [str(ActionSpace.JOINT)])]
    representations = [
        ActionRepresentation(name)
        for name in (args.export_representation or [str(ActionRepresentation.ABSOLUTE)])
    ]
    try:
        exporter = EpisodeRecorder(
            env,
            fps=control_rate(cfg),
            task=str(cfg.meta.description),
            record_ee=True,
            # The task's own surface: every state group its config declares (`state_groups`). A run states no group
            # list of its own, so a recording cannot hold a surface its task was not written as.
            observe_groups=state_groups(env),
        )
    except ValueError as exc:
        # The groups can only be checked against the built environment, so this is the earliest it can be said - and
        # it is a usage error rather than a failed run: nothing was recorded and nothing ran.
        run.close({"error": str(exc)})
        print(f"{exc}", file=sys.stderr)
        return 3
    try:
        # The diagnostics are resolved *before* the recording, because the recording's schema declares their
        # widths: a signal this run cannot read is refused here rather than discovered as a channel of zeros.
        analysis = Diagnostics(env, controller, diagnostics, env_index=video_env)
        from sensetwin.envs.sensed import sensed_specs
        recording = RunRecorder(
            run.path / "recording.rrd",
            robot=exporter.robot,
            fps=control_rate(cfg),
            num_envs=args.num_envs,
            task=str(cfg.meta.description),
            observation_blocks=exporter.observation_blocks,
            cameras={view: ("rgb",) for view in built_views} if (keep_frames and built_views) else {},
            # The lens each view is drawn through, read off the mounts the *task* declared rather than written here:
            # a recording whose schema stated a different projection from the one that rendered it would be a file
            # whose pixels mean something other than what it says. Written for the views that are recorded, so a
            # run whose frames were dropped states no lens at all. **A pad has no lens to state** — its picture is its
            # own renderer's, on its own grid, and `docs/04-hardware` §14.6 is where the two reads are compared — and
            # the pads are the views that are in `built_views` and not in this mapping.
            lenses=(
                {view: dict(camera_lenses[view].to_dict()) for view in built_views if view in camera_lenses}
                if (keep_frames and built_views)
                else {}
            ),
            record_ee=exporter.fk is not None,
            # Where the scene's bodies are, so the recording can be re-rendered without its physics
            # (`docs/11-recording` §9): every run records them, because a collection nobody asked to be replayable
            # is still one somebody may want to draw again under another light.
            scene_bodies=exporter.scene_bodies,
            scene_joints=exporter.scene_joints,
            env_index=video_env,
            frame_envs=frame_envs,
            identity=info.to_json_dict(),
            frame_encoding=args.video_encoding,
            diagnostics=analysis.channels,
            sensors=sensed_specs(env),
        )
    except (RecordingError, ValueError) as exc:
        # A run *is* its recording, so a box that cannot write one cannot run: said by name and exit 3 rather than
        # discovered as a traceback out of the first step (`recording.sdk` names a missing package, and a
        # diagnostic names the sensor or the controller it needed).
        run.close({"error": str(exc)})
        print(f"[run] {exc}", file=sys.stderr)
        return 3
    return exporter, analysis, recording, spaces, representations


def start_recording(
    recording: RunRecorder,
    exporter: Any,
    run: RunDir,
    env: Any,
    cfg: Any,
    camera_views: Sequence[str],
    frame_envs: int,
    video_env: int,
    args: argparse.Namespace,
    analysis: Diagnostics,
) -> None:
    exporter.attach(recording)
    # What the run turned out to *be*, which cannot be known before the environment exists: a dataset derived from
    # this file later has to be able to state the same task spec hash the run did, or it would be a dataset for a
    # task nobody could identify. See `recording.schema.RUN_SPEC`.
    recording.annotate(
        {
            "run": run.path.name,
            "spec_hash": env.spec.spec_hash(),
            # The same spec with its camera half left out, which is what a *drawing* of this run has to reproduce.
            # A state-only collection declares no camera group, so its `spec_hash` cannot equal the one a drawing
            # pass publishes no matter how well they agree about everything else (`tasks.spec.TaskSpec.geometry_hash`);
            # this is the number the two steps can and must share.
            "geometry_hash": env.spec.geometry_hash(),
            "observation_groups": list(exporter.groups),
            # The whole task spec, which `spec.json` holds too, because a recording has to be able to say what its
            # cameras *were*: `spec.metadata.camera_mounts` is the only per-view statement of a camera's frame,
            # placement and lens in the file, and a reader that has to project a recorded pose back into a picture
            # reads it there rather than from the sheet that configured the run
            # (`tools/track_from_recording.py`).
            "spec": env.spec.to_dict(),
            # Where each environment's frame sits in the world. A camera fixed in the world is a child of the
            # *environment*, so its world position is the mount's position moved by this — and a reader projecting a
            # recorded world-frame pose into its picture (`tools/track_from_recording.py`) cannot recover the offset
            # from anything else in the file.
            "env_origins": [[float(value) for value in origin] for origin in env.scene.env_origins.tolist()],
        }
    )
    print(
        f"[run] recording at {control_rate(cfg):.1f} Hz; tool poses "
        f"{'on' if exporter.fk is not None else 'off'}; observing "
        f"{', '.join(exporter.groups) if exporter.groups else 'nothing'} "
        f"({len(exporter.observation_blocks)} term(s)); "
        + (
            f"frames {', '.join(camera_views)} for "
            f"{'every environment' if frame_envs > 1 else f'environment {video_env}'} as {args.video_encoding}"
            if recording.schema.cameras
            else "no frames"
        )
        + (f"; diagnostics {', '.join(analysis.names)}" if analysis else "")
        + f" -> {recording.path}"
    )


def finish_recording(recording: RunRecorder, run: RunDir) -> dict:
    # Finished here rather than in `finally`, so that a run which succeeded reports the recording before the datasets
    # it also wrote; the `finally` below is for the path that never gets this far.
    manifest = recording.close()
    run.write_json("recording.json", manifest)
    print(f"[run] {recording_line(manifest)}")
    if manifest["orphan_rows"]:
        print(
            f"[run] WARNING: {manifest['orphan_rows']} environment-row(s) of the recording belong to no episode "
            f"(a discarded buffer, a settle window, or a run cut off mid-episode); the conversion drops them",
            file=sys.stderr,
        )
    return manifest
