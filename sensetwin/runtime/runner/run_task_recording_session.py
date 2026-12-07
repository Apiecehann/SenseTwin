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
from sensetwin.runs import RunDir, RunInfo
from sensetwin.sensors.vision.camera import camera_entity_name
from sensetwin.sensors.vision.isp import isp_summary
from sensetwin.learning.policies import model_diagnostics
from sensetwin.learning.recording import RecordingError, RunRecorder
from sensetwin.runtime.diagnostics import DIAGNOSTIC_NAMES, MODEL_DIAGNOSTICS, Diagnostics
from sensetwin.runtime.record import EpisodeRecorder
from sensetwin.runtime.runner.run_task_recording_options import (
    control_rate,
    state_groups,
)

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
    # costs 0.9 % of the loop (docs/usage_and_data.md).
    spaces = [ActionSpace(name) for name in (args.export_space or [str(ActionSpace.JOINT)])]
    representations = [
        ActionRepresentation(name)
        for name in (args.export_representation or [str(ActionRepresentation.ABSOLUTE)])
    ]
    exporter = _open_exporter(cfg, env, run)
    if isinstance(exporter, int):
        return exporter
    try:
        # Diagnostics are resolved before the recorder because their channel
        # widths are part of the recording schema. An unreadable signal should
        # be refused here, not discovered later as a channel of zeros.
        analysis = Diagnostics(
            env,
            controller,
            diagnostics,
            env_index=video_env,
        )
        recording = _open_run_recorder(
            args,
            env,
            cfg,
            run,
            exporter,
            analysis,
            video_env,
            built_views,
            keep_frames,
            camera_lenses,
            frame_envs,
            info,
        )
    except (RecordingError, ValueError) as exc:
        # A run cannot complete without a writable recording.
        # Report the missing package, sensor, or controller as a usage error
        # before the first step instead of surfacing a traceback.
        run.close({"error": str(exc)})
        print(f"[run] {exc}", file=sys.stderr)
        return 3
    return exporter, analysis, recording, spaces, representations


def _open_exporter(cfg: Any, env: Any, run: RunDir) -> Any:
    try:
        # Record every state group declared by the task. A run cannot invent
        # an observation surface its task was not written to produce.
        return EpisodeRecorder(
            env,
            fps=control_rate(cfg),
            task=str(cfg.meta.description),
            record_ee=True,
            observe_groups=state_groups(env),
        )
    except ValueError as exc:
        run.close({"error": str(exc)})
        print(f"{exc}", file=sys.stderr)
        return 3


def _open_run_recorder(
    args: argparse.Namespace,
    env: Any,
    cfg: Any,
    run: RunDir,
    exporter: Any,
    analysis: Diagnostics,
    video_env: int,
    built_views: Sequence[str],
    keep_frames: bool,
    camera_lenses: Mapping[str, Any],
    frame_envs: int,
    info: RunInfo,
) -> RunRecorder:
    from sensetwin.envs.sensed import sensed_specs

    return RunRecorder(
        run.path / "recording.rrd",
        robot=exporter.robot,
        fps=control_rate(cfg),
        num_envs=args.num_envs,
        task=str(cfg.meta.description),
        observation_blocks=exporter.observation_blocks,
        cameras=_camera_schema(env, built_views, keep_frames),
        lenses=_lens_schema(built_views, keep_frames, camera_lenses),
        camera_isp=_camera_isp_schema(env, built_views, keep_frames),
        record_ee=exporter.fk is not None,
        scene_bodies=exporter.scene_bodies,
        scene_joints=exporter.scene_joints,
        env_index=video_env,
        frame_envs=frame_envs,
        identity=info.to_json_dict(),
        frame_encoding=args.video_encoding,
        diagnostics=analysis.channels,
        sensors=sensed_specs(env, storage="scalar"),
    )


def _camera_schema(
    env: Any,
    built_views: Sequence[str],
    keep_frames: bool,
) -> dict[str, tuple[str, ...]]:
    if not (keep_frames and built_views):
        return {}
    hdr_views = set(env.cfg.sensors.hdr_views())
    return {
        view: (
            ("rgb", "rgb_hdr")
            if view in hdr_views
            else ("rgb",)
        )
        for view in built_views
    }


def _camera_isp_schema(
    env: Any,
    built_views: Sequence[str],
    keep_frames: bool,
) -> dict[str, dict[str, Any]]:
    if not (keep_frames and built_views):
        return {}
    # A recorded view is not always a camera: a pad's picture is its own
    # renderer's and has no camera entity, so it carries no ISP — the same rule
    # the lens schema states by skipping a view it has no lens for.
    cameras = set(env.cfg.sensors.views)
    summaries: dict[str, dict[str, Any]] = {}
    for view in built_views:
        if view not in cameras:
            continue
        sensor = env.scene[camera_entity_name(view)]
        summary = isp_summary(getattr(sensor.cfg, "isp_cfg", None))
        if summary is not None:
            summaries[view] = summary
    return summaries


def _lens_schema(
    built_views: Sequence[str],
    keep_frames: bool,
    camera_lenses: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    if not (keep_frames and built_views):
        return {}
    # State the lens actually used by each recorded camera. Pad images have
    # their own renderer grid and therefore intentionally have no lens entry.
    return {
        view: dict(camera_lenses[view].to_dict())
        for view in built_views
        if view in camera_lenses
    }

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
            "camera_isp": {
                camera.view: dict(camera.isp)
                for camera in recording.schema.cameras
                if camera.isp is not None
            },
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
