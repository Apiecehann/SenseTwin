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
from sensetwin.runtime.runlog import RunDir, RunInfo
from sensetwin.learning.policies import model_diagnostics
from sensetwin.learning.recording import RecordingError, RunRecorder
from sensetwin.runtime.diagnostics import DIAGNOSTIC_NAMES, MODEL_DIAGNOSTICS, Diagnostics
from sensetwin.runtime.record import EpisodeRecorder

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
