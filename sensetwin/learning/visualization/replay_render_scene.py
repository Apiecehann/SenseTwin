"""The built scene and the drawing pass: what is written into the simulation and what comes back out.

``check_scene`` refuses a rebuilt scene that is not the one a recording was made in, ``_write_poses`` puts a
recorded row back into the simulation, and ``replay`` walks the recording's rows, draws each view once and writes
the variant as a run of its own. They sit beside the tool because it is the tool's ``main`` that builds the scene
and calls them.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch

from sensetwin.learning.export.episode import ObservationBlock
from sensetwin.learning.export.record import BatchStep
from sensetwin.sensors.vision.camera import CAMERA_ENTITY_PREFIX
from sensetwin.sensors.vision.camera_frames import (
    CameraFrameError,
    camera_sensors,
    draw_frames,
)
from sensetwin.runs import EpisodeRecord, RunDir
from sensetwin.learning.recording.reader import Recording
from sensetwin.learning.recording.recorder import RunRecorder
from sensetwin.learning.recording.schema import ACTION_GRIPPER, ACTION_JOINT, ACTION_POSE, STATE_GRIPPER, STATE_JOINT, STATE_POSE, RecordingError, observation_path, scene_path, scene_joint_path, ROLE_SCENE_JOINT
from sensetwin.learning.visualization.replay_render_reader import declared_views, observation_blocks_of, pose_bodies
from sensetwin.sensors.vision.isp import isp_summary


def camera_views_of(env: Any) -> tuple[str, ...]:
    """Returns the camera views the built scene actually carries, in the scene's own order [-].

    Read off the scene rather than off the config, because that is the question a replay asks: which views *exist* to
    be drawn. The prefix is the tier's (`sensetwin.sensors.camera.CAMERA_ENTITY_PREFIX`), read from the one function that
    holds that mapping rather than written out here.
    """
    prefix = CAMERA_ENTITY_PREFIX
    return tuple(
        str(key)[len(prefix) :] for key in env.scene.keys() if str(key).startswith(prefix)
    )


def _sensors(env: Any, views: Sequence[str]) -> dict[str, Any]:
    """Returns each view's camera sensor, refusing a view the built scene does not carry.

    Raises:
        RecordingError: If the scene carries no camera for a view, naming the ones it does.
    """
    try:
        return camera_sensors(env, views)
    except CameraFrameError as exc:
        raise RecordingError(str(exc)) from exc


def _draw_frames(
    env: Any,
    sensors: dict[str, Any],
    data_types: dict[str, tuple[str, ...]],
    *,
    env_ids: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Draws every view once and returns what a recording logs.

    The camera's own clock is advanced before reading, which is what makes a replay's read render at all: a camera states no
    period of its own, so a read draws when the scene has moved on since the last one, and a replay takes no steps for
    that to happen. A sheet that states a period for its cameras is advanced by that period instead, which is the same
    call with the file's own number.

    A backend that keeps its own scene copy synchronizes it at most once per physics step.
    Replay changes poses without taking such steps, so invalidate that cadence for every row
    before any camera reads it. The Warp tracer reads the current state directly; invalidating
    the shared cadence is harmless for that backend too (``docs/learning/recording/README.md``).
    """
    return draw_frames(env, sensors, data_types, env_ids=env_ids)


def _write_poses(env: Any, recording: Recording, row: int, bodies: Sequence[str]) -> None:
    """Writes one row's joints and body poses into the simulation.

    The joints are the arm's then the gripper's, which is the order the recording's two state channels are in; the poses
    are root link poses, which is what the recording holds and what an articulation's links follow from once the
    kinematics are forwarded.
    """
    ids = torch.arange(int(env.num_envs), dtype=torch.int64, device=env.device)
    joints = np.concatenate(
        [recording.channel(STATE_JOINT)[row], recording.channel(STATE_GRIPPER)[row]], axis=-1
    ).astype(np.float32)
    fingers = torch.tensor(list(env.finger_joint_ids), dtype=torch.int64, device=env.device)
    joint_ids = torch.cat([env.arm_joint_ids_torch, fingers])
    env.scene["robot"].write_joint_position_to_sim_index(
        position=torch.as_tensor(joints, device=env.device), joint_ids=joint_ids, env_ids=ids
    )
    for channel in recording.schema.channels:
        if channel.role != ROLE_SCENE_JOINT:
            continue
        asset=env.scene[channel.name]
        indices=asset.find_joints(list(channel.names),preserve_order=True)[0]
        if len(indices)!=channel.width:
            raise RecordingError(f"{channel.path} cannot resolve all recorded joints")
        asset.write_joint_position_to_sim_index(
            position=torch.as_tensor(recording.channel(channel.path)[row],device=env.device,dtype=torch.float32),
            joint_ids=torch.tensor(indices,device=env.device,dtype=torch.int64),env_ids=ids)
    for body in bodies:
        pose = recording.channel(scene_path(body))[row].astype(np.float32)
        env.scene[body].write_root_link_pose_to_sim_index(
            root_pose=torch.as_tensor(pose, device=env.device), env_ids=ids
        )
    restore = getattr(env, "restore_recorded_observations", None)
    if restore is not None:
        restore(recording, row)


def _snapshot(recording: Recording, row: int, blocks: Sequence[ObservationBlock]) -> BatchStep:
    """Returns one recorded row as the step container a recording is written from.

    Every channel is the recorded one, sliced at its row: the replay changes what the scene looks like and not what it
    did.
    """
    channels = recording.channels
    envs = int(recording.num_envs)
    arms = int(recording.schema.robot_spec.num_arms)
    observation = (
        np.concatenate([channels[observation_path(block.name)][row] for block in blocks], axis=-1)
        if blocks
        else None
    )
    return BatchStep(
        env_ids=np.arange(envs, dtype=np.int64),
        joint_position=channels[STATE_JOINT][row],
        gripper_position=channels[STATE_GRIPPER][row],
        action_joint=channels[ACTION_JOINT][row],
        action_gripper=channels[ACTION_GRIPPER][row],
        ee_state=channels[STATE_POSE][row].reshape(envs, arms, 7) if STATE_POSE in channels else None,
        ee_action=channels[ACTION_POSE][row].reshape(envs, arms, 7) if ACTION_POSE in channels else None,
        observation=observation,
        observation_blocks=tuple(blocks) if blocks else (),
        scene_pose={body: channels[scene_path(body)][row] for body in pose_bodies(recording)},
        scene_joint={c.name:channels[c.path][row] for c in recording.schema.channels
                     if c.role==ROLE_SCENE_JOINT},
    )


def _episode_record(event: Any, episode: int) -> EpisodeRecord:
    """Returns one of the recording's closings as the flat record a run writes to ``metrics.jsonl``.

    The outcome travels; the `seed` and the `trial` travel with it, because they are what names the layout the episode
    was of and a replayed run whose episodes cannot be traced back to their trials is a gallery nobody can line up
    against the collection it came from.
    """
    extra = dict(event.extra)
    return EpisodeRecord(
        env_id=int(event.env_id),
        episode=int(episode),
        steps=int(extra.get("steps", event.length)),
        total_return=float(extra.get("total_return", 0.0)),
        success=bool(event.success),
        first_success_step=int(extra.get("first_success_step", -1)),
        terminated=bool(extra.get("terminated", False)),
        truncated=bool(extra.get("truncated", False)),
        extra={key: extra[key] for key in ("seed", "trial") if key in extra},
    )


def check_scene(env: Any, recording: Recording, recorded_views: Sequence[str]) -> None:
    """Refuses a rebuilt scene that is not the one the recording was made in.

    **Two gates, because there are two kinds of recording.** One that keeps frames is gated on the task's full
    ``spec_hash``: its pictures *are* its observation surface, so drawing it in a scene built from another surface would
    be a different dataset. One that keeps no frames is gated on ``geometry_hash`` and on its own declared views, and it
    has to be: a state-only collection builds no camera and so declares no camera group, which is part of the full hash —
    the two can never agree there by construction (`tasks.spec.TaskSpec.geometry_hash`). The scene still has to be
    *this* scene, which is what the geometry hash says, and the cameras drawn are the ones the run declared.

    Args:
        env: The environment built from the task config.
        recording: The recording being replayed.
        recorded_views: The views the recording keeps frames of.

    Raises:
        RecordingError: If the recording states a hash and the built environment publishes another, if the scene carries
            no camera for a view the recording has frames of, or if a state-only recording's declared views are not the
            ones this scene builds.
    """
    built = tuple(view for view in camera_views_of(env))
    stated = str(recording.identity.get("spec_hash", ""))
    if recorded_views:
        published = env.spec.spec_hash()
        if stated and stated != published:
            raise RecordingError(
                f"this recording is of task spec {stated} and the scene built from this config is {published}; the "
                f"state, the actions and the frames of a run belong to one observation surface, so a drawing of another "
                f"is a different dataset rather than a re-drawing of this one"
            )
        _sensors(env, recorded_views)
        return
    # A recording that kept no frames: a state-only collection, which is what a second pass exists to draw.
    geometry = str(recording.identity.get("geometry_hash", ""))
    if not geometry:
        raise RecordingError(
            f"{recording.path} keeps no frames and states no geometry hash, so there is nothing that says the scene "
            f"built here is the one it was collected in; a state-only collection records both the hash and the views it "
            f"declared, and this file predates one of them"
        )
    published = env.spec.geometry_hash()
    if geometry != published:
        raise RecordingError(
            f"this recording is of task geometry {geometry} and the scene built from this config is {published}; a "
            f"drawing of another scene would put this run's poses on bodies that are not the ones that moved"
        )
    declared = declared_views(recording)
    if not declared:
        raise RecordingError(
            f"{recording.path} keeps no frames and declares no camera views, so there is nothing to draw it through; a "
            f"state-only collection states the views a later pass rebuilds (`docs/envs/README.md`)"
        )
    missing = [view for view in declared if view not in built]
    if missing:
        raise RecordingError(
            f"this recording declares camera view(s) {missing} and the scene built from this config carries {list(built)}"
            f"; the views a drawing rebuilds are the ones the run declared, so a view the scene does not carry is one it "
            f"cannot draw"
        )


def replay(
    recording: Recording,
    env: Any,
    *,
    run: RunDir,
    seed: int | None,
    rows: int,
    frame_encoding: str,
    frame_envs: int,
    env_index: int,
    warmup_frames: int = 0,
    views: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Draws one variant of a recording and writes it as a run of its own.

    Args:
        recording: The run being replayed.
        env: The environment built from the task config, at the recording's width.
        run: The run directory this variant is written into.
        seed: The appearance seed, or ``None`` to draw nothing and re-draw the scene's own look.
        rows: How many of the recording's rows to replay.
        frame_encoding: How the colour frames are stored.
        frame_envs: How many environments' frames every row holds.
        env_index: Which environment's frames the single-world path is of.
        warmup_frames: Unrecorded render frames at the first pose, with no physics.
        views: The views to draw, or ``None`` to take the recording's own — which is every frame it holds, and the
            views it declared when it holds none. A caller that has already decided passes them: the pads are
            dropped by name before this point, because a pad's picture cannot be drawn again
            (``tools/replay_render.py``).

    Returns:
        The recording's manifest, after the file is closed.
    """
    from isaaclab_newton.physics.newton_manager import NewtonManager  # noqa: PLC0415 - only a replay needs it

    blocks = observation_blocks_of(recording)
    bodies = pose_bodies(recording)
    # What this drawing keeps: the recording's own frames when it holds them, and its declared views when it kept none.
    recorded = list(views) if views is not None else (
        [camera.view for camera in recording.schema.cameras] or list(declared_views(recording))
    )
    data_types = {camera.view: tuple(camera.data_types) for camera in recording.schema.cameras}
    for view in recorded:
        data_types.setdefault(view, ("rgb",))
    # The lens each view is drawn through: the recording's own for a view it holds frames of, because its pixels mean
    # what that projection says. A view only *declared* has no recorded lens — a state-only run built no camera to state
    # one from — so it is drawn through the mount's own, which is the same lens the run would have built.
    lenses = {
        camera.view: dict(camera.lens) for camera in recording.schema.cameras if camera.lens is not None
    }
    sensors = _sensors(env, recorded)
    # The closings keyed by the step they ended on: the replay walks the recording's rows, so an episode closes where it
    # closed in the run, and the recorder checks each length against its own count of the rows it has been given.
    closings: dict[int, list[Any]] = {}
    for event in recording.events:
        closings.setdefault(int(event.step), []).append(event)
    counters: dict[int, int] = {}

    if seed is not None:
        # One draw for the whole variant, from a stream the seed states: the same seed is the same look, and the rig is
        # asked for because a "look" no frame shows a difference in is not a variant
        # (docs/envs/appearance.md).
        env.draw_appearance(generator=torch.Generator().manual_seed(int(seed)), redraw_lighting=True)

    recorder = RunRecorder(
        run.path / "recording.rrd",
        robot=recording.schema.robot_spec,
        fps=recording.fps,
        num_envs=recording.num_envs,
        task=str(recording.schema.task),
        observation_blocks=blocks,
        cameras={view: data_types[view] for view in recorded},
        lenses=lenses,
        camera_isp={
            view: summary
            for view, sensor in sensors.items()
            if (
                summary := isp_summary(
                    getattr(sensor.cfg, "isp_cfg", None)
                )
            )
            is not None
        },
        record_ee=STATE_POSE in recording.channels,
        scene_bodies=bodies,
        scene_joints={c.name:c.names for c in recording.schema.channels if c.role==ROLE_SCENE_JOINT},
        env_index=int(env_index),
        frame_envs=int(frame_envs),
        frame_encoding=frame_encoding,
        identity={
            **dict(recording.identity),
            "run_id": run.path.name,
            # **The spec is the drawn run's own and not the source's.** A replay states its cameras and its appearance
            # itself — that is what a variant is — so inheriting the collection's ``spec`` would tell every reader of this
            # file that its frames were drawn through the *source's* cameras, which is the one statement a variant exists
            # to change (`tools/track_from_recording.py` places a camera by ``spec.metadata.camera_mounts``). The rest of
            # the identity is the source's, because it is the source's run.
            "spec": env.spec.to_dict(),
            # The drawn run's spec hashes replace the source's. A state-only source has no camera group, while this
            # replay does; carrying the source hash forward makes every exported dataset and trained checkpoint fail
            # the eval gate against the very scene that produced its frames.
            "spec_hash": env.spec.spec_hash(),
            "geometry_hash": env.spec.geometry_hash(),
            "replay": {
                "of": str(recording.path),
                "appearance_seed": None if seed is None else int(seed),
                "rows": int(rows),
                "warmup_frames": int(warmup_frames),
                "physics": "none: the poses are written and the kinematics forwarded",
            },
        },
    )
    selected_envs = (
        (int(env_index),)
        if int(frame_envs) == 1
        else tuple(range(int(frame_envs)))
    )
    for row in range(int(rows)):
        _write_poses(env, recording, row, bodies)
        NewtonManager.forward()
        if row==0:
            for _ in range(warmup_frames):
                _draw_frames(
                    env,
                    sensors,
                    data_types,
                    env_ids=selected_envs,
                )
        recorder.log_row(_snapshot(recording, row, blocks))
        recorder.log_cameras(
            _draw_frames(
                env,
                sensors,
                data_types,
                env_ids=selected_envs,
            ),
            env_ids=selected_envs,
        )
        for event in closings.get(int(recording.steps[row]), ()):
            # The recorded closing, handed on as it is: a replay draws the run again and does not re-decide it, and the
            # recorder restamps the step it is written at with its own counter.
            recorder.log_episodes([event])
            counters[int(event.env_id)] = counters.get(int(event.env_id), 0) + 1
            run.append_metrics(_episode_record(event, counters[int(event.env_id)]).to_json_dict())
    return recorder.close()
