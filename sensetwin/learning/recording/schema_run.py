"""The schema a run writes: one episode's closing, the aggregate, and the one place its channels are composed.

:class:`EpisodeEvent` is a single episode's closing row, :class:`RunSchema` is everything a reader needs to describe
a recording other than its numbers, and :func:`build_schema` builds the channel list — the robot's state and action
channels, then the observation blocks, the scene bodies, the diagnostics and the camera views. It is separate because
the aggregate is the document the file carries rather than one of the records in it; ``recording/schema.py``
re-exports all three.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from sensetwin.learning.export.episode import ObservationBlock, RobotSpec

from sensetwin.learning.recording.schema_channel import ChannelSpec
from sensetwin.learning.recording.schema_camera import CameraSpec
from sensetwin.learning.recording.schema_names import ACTION_GRIPPER, ACTION_JOINT, ACTION_POSE, ENCODING_JPEG, LAYOUT_POSE, ROLE_ACTION, ROLE_DIAGNOSTIC, ROLE_OBSERVATION, ROLE_SCENE, ROLE_SCENE_JOINT, ROLE_STATE, SCENE_POSE_WIDTH, SCHEMA_VERSION, STATE_GRIPPER, STATE_JOINT, STATE_POSE
from sensetwin.learning.recording.schema_paths import observation_path, scene_path, scene_joint_path


@dataclass(frozen=True, slots=True)
class EpisodeEvent:
    """One episode's closing, as the recorder that counted it saw it.

    Attributes:
        env_id: Environment the episode ran in.
        index: Episode index [-], in the order episodes closed.
        length: Control steps the episode holds [-].
        success: Whether the task's own predicate latched.
        extra: Anything else the caller attached, JSON-serializable.
        step: The control step of the row the episode ended on [-].
    """

    env_id: int
    index: int
    length: int
    success: bool
    extra: Mapping[str, Any] = field(default_factory=dict)
    step: int = -1

    def to_dict(self) -> dict[str, Any]:
        """Returns the event's own fields, without the step it sits at.

        The extras are **flattened into the same object**, which is how :meth:`export.episode.Episode.to_meta` treats
        them, because an episode's line is read by the same callers. An extra named after one of the four counted
        fields is refused rather than silently overwriting the count it sits beside.

        Raises:
            ValueError: If an extra is named ``env_id``, ``index``, ``length`` or ``success``.
        """
        payload = {
            "env_id": int(self.env_id),
            "index": int(self.index),
            "length": int(self.length),
            "success": bool(self.success),
        }
        clashing = sorted(set(self.extra) & set(payload))
        if clashing:
            raise ValueError(
                f"an episode's extras include {clashing}, which are the fields the recording counts with; an episode's "
                f"line carries one value per field"
            )
        payload.update(self.extra)
        return payload


@dataclass(frozen=True, slots=True)
class RunSchema:
    """Everything a reader needs to describe a recording, other than its numbers.

    Attributes:
        fps: Control rate of the recorded steps [Hz].
        num_envs: Environments each row carries [-].
        task: Task description the episodes carry.
        robot: :meth:`export.episode.RobotSpec.to_dict` output — the robot the rows are read from.
        channels: Every per-step channel, in the order they are logged.
        cameras: Every camera view, in the order the task declares them.
        env_index: Which environment the camera frames are of [-], and the one a diagnostic scoped to ``recorded`` is
            of. A camera is one tiled sensor over every environment, so this says whose world the pictures are of and
            not which worlds were rendered.
        frame_envs: How many environments' frames every row holds [-]. ``1`` is one world's, written to
            ``cameras/<view>/image``; more is each of the first ``frame_envs`` worlds', one entity each
            (``cameras/<view>/env_<k>/image``), which is what a dataset needs to give every episode a video.
        version: :data:`SCHEMA_VERSION` at the time of recording [-].
    """

    fps: float
    num_envs: int
    task: str
    robot: Mapping[str, Any]
    channels: tuple[ChannelSpec, ...]
    cameras: tuple[CameraSpec, ...] = ()
    env_index: int = 0
    frame_envs: int = 1
    version: int = SCHEMA_VERSION
    sensors: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.num_envs < 1:
            raise ValueError(f"a recording holds {self.num_envs} environment(s)")
        if self.fps <= 0:
            raise ValueError(f"a recording is at {self.fps} Hz")
        if not 0 <= int(self.env_index) < int(self.num_envs):
            raise ValueError(
                f"environment {self.env_index} is not one of the run's {self.num_envs} environment(s), so there is "
                f"no world whose frames could be kept"
            )
        if not 1 <= int(self.frame_envs) <= int(self.num_envs):
            raise ValueError(
                f"a recording cannot hold {self.frame_envs} environment(s)' frames out of {self.num_envs}"
            )
        paths = [channel.path for channel in self.channels]
        duplicates = sorted({path for path in paths if paths.count(path) > 1})
        if duplicates:
            raise ValueError(f"two channels share the entity path(s) {duplicates}; one path holds one block")

    @property
    def robot_spec(self) -> RobotSpec:
        """The robot, rebuilt from the recorded description."""
        return RobotSpec.from_dict(self.robot)

    def channel(self, name: str) -> ChannelSpec:
        """Returns the channel a block name belongs to.

        Args:
            name: Block name, e.g. ``privileged.cup_pos_in_base``.

        Returns:
            Its channel.

        Raises:
            KeyError: If no channel has that name, naming the ones that do.
        """
        for channel in self.channels:
            if channel.name == name:
                return channel
        raise KeyError(f"no channel for block {name!r}; this recording has {[c.name for c in self.channels]}")

    def channel_by_path(self, path: str) -> ChannelSpec:
        """Returns the channel logged at an entity path.

        Args:
            path: Entity path.

        Returns:
            Its channel.

        Raises:
            KeyError: If no channel is logged there, naming the ones that are.
        """
        for channel in self.channels:
            if channel.path == path:
                return channel
        raise KeyError(f"no channel at {path!r}; this recording has {[c.path for c in self.channels]}")

    def camera(self, view: str) -> CameraSpec:
        """Returns one camera view.

        Args:
            view: View name.

        Returns:
            Its spec.

        Raises:
            KeyError: If the recording has no such view, naming the ones it has.
        """
        for camera in self.cameras:
            if camera.view == view:
                return camera
        raise KeyError(f"no camera view {view!r}; this recording has {[c.view for c in self.cameras]}")

    def to_dict(self) -> dict[str, Any]:
        """Returns the whole schema as JSON-serializable data."""
        return {
            "version": int(self.version),
            "fps": float(self.fps),
            "num_envs": int(self.num_envs),
            "task": self.task,
            "robot": dict(self.robot),
            "channels": [channel.to_dict() for channel in self.channels],
            "cameras": [camera.to_dict() for camera in self.cameras],
            "env_index": int(self.env_index),
            "frame_envs": int(self.frame_envs),
            **({"sensors": dict(self.sensors)} if self.sensors else {}),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RunSchema:
        """Rebuilds the schema from :meth:`to_dict` output."""
        return cls(
            fps=float(data["fps"]),
            num_envs=int(data["num_envs"]),
            task=str(data.get("task", "")),
            robot=dict(data["robot"]),
            channels=tuple(ChannelSpec.from_dict(entry) for entry in data["channels"]),
            cameras=tuple(CameraSpec.from_dict(entry) for entry in data.get("cameras", ())),
            env_index=int(data.get("env_index", 0)),
            frame_envs=int(data.get("frame_envs", 1)),
            version=int(data.get("version", SCHEMA_VERSION)),
            sensors=dict(data.get("sensors", {})),
        )


def build_schema(
    robot: RobotSpec,
    *,
    fps: float,
    num_envs: int,
    task: str = "",
    observation_blocks: Sequence[ObservationBlock] = (),
    cameras: Mapping[str, Sequence[str]] | None = None,
    lenses: Mapping[str, Mapping[str, Any]] | None = None,
    camera_isp: Mapping[str, Mapping[str, Any]] | None = None,
    record_ee: bool = False,
    scene_bodies: Sequence[str] = (),
    scene_joints: Mapping[str, Sequence[str]] | None = None,
    frame_encoding: str = ENCODING_JPEG,
    env_index: int = 0,
    frame_envs: int = 1,
    diagnostics: Sequence[ChannelSpec] = (),
    sensors: Mapping[str, Mapping[str, Any]] | None = None,
) -> RunSchema:
    """Returns the schema of a recording that is about to be made.

    The channel names are the ones the export layer's own layouts use - an arm's joint names with the arm prefixed,
    ``arm.panda_joint1`` - because a recording and a dataset that name the same column differently are two
    vocabularies for one number, and the reader would have to know which one it was holding.

    Args:
        robot: The robot the rows are read from.
        fps: Control rate [Hz].
        num_envs: Environments each row carries [-].
        task: Task description the episodes carry.
        observation_blocks: What the recorded observation's columns are, one block per term.
        cameras: View name to the data types recorded for it.
        lenses: View name to the lens its frames are drawn through, as ``LensModel.to_dict`` writes it. A view with no
            entry declares no lens, which is what a recording made before this field existed reads as. A lens for a view
            that is not recorded is refused: it would describe frames that do not exist.
        record_ee: Whether tool poses are logged, which decides whether the two pose channels exist at all.
        scene_bodies: Names of the scene's own bodies — the robot and every rigid object — whose world pose is logged,
            one channel each. Empty logs none, which is what a recording with no scene behind it holds. A name repeated,
            or one that cannot be an entity path, is refused.
        frame_encoding: How colour frames are stored, one of :data:`FRAME_ENCODINGS`.
        env_index: Which environment's camera frames are kept [-], when only one world's are.
        frame_envs: How many environments' frames every row holds [-]; see :attr:`RunSchema.frame_envs`.
        diagnostics: Channels an analysis attached, each one a :data:`ROLE_DIAGNOSTIC` channel and each one logged every
            step like the rest (`recording.recorder.RunRecorder.log_diagnostics`).

    Returns:
        The schema, with every channel the recorder will log.

    Raises:
        ValueError: If an observation block's name cannot be an entity path, the encoding is not one of the two, the
            environment index is not one of the run's, a diagnostic is not a diagnostic, or a lens names a view that is
            not recorded.
    """
    arm_count = robot.num_arms
    joint_names = tuple(f"{arm.name}.{name}" for arm in robot.arms for name in arm.joint_names)
    finger_names = tuple(f"{arm.name}.{name}" for arm in robot.arms for name in arm.gripper_joint_names)
    command_names = tuple(f"{arm.name}.{name}" for arm in robot.arms for name in arm.gripper_command_names)
    pose_width = 7 * arm_count

    channels: list[ChannelSpec] = [
        ChannelSpec(path=STATE_JOINT, name="joint_position", role=ROLE_STATE, width=len(joint_names), names=joint_names),
        ChannelSpec(
            path=STATE_GRIPPER,
            name="gripper_position",
            role=ROLE_STATE,
            width=len(finger_names),
            names=finger_names,
        ),
        ChannelSpec(
            path=ACTION_JOINT, name="joint_targets", role=ROLE_ACTION, width=len(joint_names), names=joint_names
        ),
        ChannelSpec(
            path=ACTION_GRIPPER, name="gripper_command", role=ROLE_ACTION, width=len(command_names), names=command_names
        ),
    ]
    if record_ee:
        channels.insert(
            2, ChannelSpec(path=STATE_POSE, name="ee_pose", role=ROLE_STATE, width=pose_width, layout=LAYOUT_POSE)
        )
        channels.append(
            ChannelSpec(path=ACTION_POSE, name="ee_target_pose", role=ROLE_ACTION, width=pose_width, layout=LAYOUT_POSE)
        )
    for block in observation_blocks:
        channels.append(
            ChannelSpec(
                path=observation_path(block.name),
                name=block.name,
                role=ROLE_OBSERVATION,
                width=len(block.channels),
                names=tuple(block.channels),
            )
        )
    bodies = tuple(str(body) for body in scene_bodies)
    duplicated = sorted({body for body in bodies if bodies.count(body) > 1})
    if duplicated:
        raise ValueError(
            f"scene body name(s) {duplicated} were declared twice; a recording holds one pose per body, so two channels "
            f"for one body would be two answers to one question"
        )
    for body in bodies:
        channels.append(
            ChannelSpec(
                path=scene_path(body),
                name=body,
                role=ROLE_SCENE,
                width=SCENE_POSE_WIDTH,
                layout=LAYOUT_POSE,
            )
        )
    for body,names in (scene_joints or {}).items():
        channels.append(ChannelSpec(path=scene_joint_path(body),name=body,
            role=ROLE_SCENE_JOINT,width=len(names),names=tuple(names)))
    for diagnostic in diagnostics:
        if diagnostic.role != ROLE_DIAGNOSTIC:
            raise ValueError(
                f"channel {diagnostic.path!r} was passed as a diagnostic and is a {diagnostic.role}; an analysis adds "
                f"diagnostics, and a state channel is not one"
            )
        channels.append(diagnostic)
    from sensetwin.learning.recording.recorder_sensed import sensed_channels
    channels.extend(sensed_channels(sensors or {}))
    declared = dict(lenses or {})
    declared_isp = dict(camera_isp or {})
    unknown_views = sorted(
        (set(declared) | set(declared_isp)) - set(cameras or {})
    )
    if unknown_views:
        raise ValueError(
            f"camera metadata was declared for {unknown_views}, which this "
            f"recording carries no frames of; the views it records "
            f"are {sorted(cameras or {})}. A lens describes pictures, so one without pictures describes nothing"
        )
    specs = tuple(
        CameraSpec(
            view=str(view),
            data_types=tuple(str(name) for name in data_types),
            encoding=str(frame_encoding),
            lens=None if view not in declared else declared[view],
            isp=(
                None if view not in declared_isp else dict(declared_isp[view])
            ),
        )
        for view, data_types in (cameras or {}).items()
    )
    return RunSchema(
        fps=float(fps),
        num_envs=int(num_envs),
        task=str(task),
        robot=robot.to_dict(),
        channels=tuple(channels),
        cameras=specs,
        env_index=int(env_index),
        frame_envs=int(frame_envs),
        sensors=dict(sensors or {}),
        version=3 if sensors else SCHEMA_VERSION,
    )
