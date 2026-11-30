"""Recording a run into episodes: the environment side of the export seam.

:mod:`export` is numpy and simulator-free; this is the adapter that reads a *built* environment into the plain arrays
it wants, and it is the only file in the export path that knows the simulator exists. It lives in ``runtime`` for the
same reason :mod:`runtime.instance` does - it drives environments - and it keeps the dependency direction intact:
``export`` never imports this, and this imports ``export``.

Two reads per control step, and the order is the one thing that matters:

* :meth:`EpisodeRecorder.before_step` takes the **measured** state, the tool poses and the **observation the controller
  was handed**, *before* physics advances, so the row describes the state the action was chosen from;
* :meth:`EpisodeRecorder.after_step` takes the **commanded** arm targets - the articulation's own
  ``joint_pos_target``, i.e. what the action term actually wrote, whatever the term was - the raw gripper channel from
  the action vector the caller passed in, and the forward-kinematic tool pose of that target.

Reading the target after the step is deliberate. It is the only moment it exists, and it survives the resets that
happen inside the step for the environments whose episode just ended - which is exactly the row whose target a
before-the-step read could not have seen.

**The observation is read, not recomputed.** A manager-based environment computes every group at the end of every step
and keeps it in ``env.obs_buf``, which is the same tensor :class:`policy.adapter.ModelController` hands a model on the
next step - so the recorded column and the column a policy sees are the same numbers by construction rather than by two
code paths agreeing. The one case where the buffer is empty is the very first step of a process, before any reset has
computed anything; there the group is computed once (:meth:`EpisodeRecorder._observations`) and the values are the same
because no physics has run in between.

Recording an observation is what makes a dataset trainable. The robot state alone is nine numbers and the task's own
observation is 27 - the cup's pose, the goal and the side command are not proprioception and are not derivable from a
joint vector - so a dataset exported without one can only train a policy that cannot see the task. The groups are
**declared** rather than discovered, for the same reason :class:`~policy.adapter.ModelController` declares them: which
set a model is handed is this study's independent variable.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch

from sensetwin.sim.deps.fk import ForwardKinematics
from sensetwin.learning.export.episode import Episode, ObservationBlock, RobotSpec
from sensetwin.learning.export.episode import ArmSpec
from sensetwin.learning.export.record import BatchStep, TrajectoryRecorder
from sensetwin.learning.recording.schema import EpisodeEvent
from sensetwin.envs.spec import ObservationKind, observation_channel_names

__all__ = ["EpisodeRecorder", "blocks_for_groups", "body_pose", "scene_body_names"]

TOOL_BODIES: tuple[str, ...] = ("panda_leftfinger", "panda_rightfinger")
"""Bodies whose link origins are averaged to make the tool point.

Not the hand: the grasp happens *between* the fingers, and the tool point this project has used since
:mod:`hardware.kinematics` is that midpoint - 0.0584 m below the hand body on this Franka.
"""

ORIENTATION_BODY: str = "panda_hand"
"""Body whose orientation is the tool's. The fingers are prismatic children of the hand, so they share it."""

SCENE_FAMILIES: tuple[str, ...] = ("articulations", "rigid_objects")
"""The scene's own dictionaries a poseable body is found in, in the order their names are written [-].

The robot first, because its root pose is the one a replay cannot do without, and then the rigid objects. **Discovered
rather than declared**, which is the opposite of how an observation group is chosen: a group list is this study's
independent variable and has to be a decision, while "which bodies the scene holds" is a fact about the scene that a
hand-written list can only get wrong — and the one failure that matters here is a *missing* body, which draws a scene
that is not the one that was recorded.
"""


def body_pose(env: Any, name: str) -> np.ndarray:
    """Returns one body's world pose, as a recording holds it.

    The **root link's** world pose, which is the one thing a body's placement needs: a link's pose is a function of its
    articulation's root and joints, and the joints are recorded beside these, so the pair reproduces every link —
    measured, a forward evaluation from the recorded joints reproduces ``body_link_pose_w`` with a maximum position
    error of 0.0 m (`docs/10-export` §6a). Reading the links instead would record the same fact many times over, and a
    replay would have no joints to write.

    Args:
        env: The built environment.
        name: Body name, as the scene names it.

    Returns:
        ``(num_envs, 7)`` float32 on the host: three position components [m] then ``xyzw``.
    """
    return env.scene[name].data.root_link_pose_w.torch.detach().to("cpu").numpy().astype(np.float32)


def scene_body_names(env: Any) -> tuple[str, ...]:
    """Returns the names of the scene's own poseable bodies, in the order their poses are written.

    Args:
        env: The built environment. An object with no scene — a fake, or an environment whose scene was not built —
            yields nothing, which is what a recording of it holds.

    Returns:
        Every articulation's name, then every rigid object's.
    """
    scene = getattr(env, "scene", None)
    if scene is None:
        return ()
    names: list[str] = []
    for family in SCENE_FAMILIES:
        names.extend(str(name) for name in (getattr(scene, family, None) or {}))
    return tuple(names)


def blocks_for_groups(env: Any, groups: Sequence[str]) -> tuple[ObservationBlock, ...]:
    """Returns the channel vocabulary of the declared observation groups, from the environment's own manager.

    One block per observation **term**, named ``<group>.<term>``, because that is the structure the task declares and
    it is the structure a reader needs: 27 flat column names cannot say that four of them are one quaternion, and a
    training script that wanted to drop a term would have to count columns.

    Args:
        env: The built environment.
        groups: Group names, in the order the columns are concatenated.

    Returns:
        One block per term, in group order then term order.

    Raises:
        ValueError: If the environment does not publish a declared group; publishes it as a dict of terms rather than
            as one concatenated vector; declares a term that is not a vector; or declares a group that is not state at
            all — an image group is frames, and frames are recorded as frames (``--video``), not as one column per
            pixel. All of them name what the environment does have.
    """
    if not groups:
        return ()
    manager = env.observation_manager
    available = tuple(manager.active_terms)
    missing = [name for name in groups if name not in available]
    if missing:
        raise ValueError(
            f"environment publishes observation groups {available}, which do not include {missing}; a recording's "
            f"groups are declared, not discovered"
        )
    spec = getattr(env, "spec", None)
    observations = getattr(spec, "observations", None)
    kinds = {group.name: group.kind for group in observations.groups} if observations is not None else {}
    blocks: list[ObservationBlock] = []
    for group in groups:
        kind = kinds.get(group)
        if kind is not None and kind is not ObservationKind.STATE:
            raise ValueError(
                f"observation group {group!r} carries {kind} data and not state columns, so there is no one column per "
                f"channel to write: a camera's frames are recorded as frames against the step timeline "
                f"(`tools/run_task.py --video`), and a dataset takes them from the recording as videos. Record "
                f"{group!r} out of the group list, or record it with `--video`"
            )
        if not manager.group_obs_concatenate.get(group, True):
            raise ValueError(
                f"observation group {group!r} concatenates its terms into a dict rather than a vector, so its columns "
                f"have no single order to record them in"
            )
        terms = list(manager.active_terms[group])
        dims = list(manager.group_obs_term_dim[group])
        if len(terms) != len(dims):
            raise ValueError(
                f"observation group {group!r} names {len(terms)} term(s) and describes {len(dims)} shape(s)"
            )
        for term, shape in zip(terms, dims, strict=True):
            widths = tuple(int(size) for size in shape)
            if len(widths) > 1:
                raise ValueError(
                    f"observation term {group}.{term} has shape {widths}; a recording names one channel per column, "
                    f"so a term has to be a vector"
                )
            width = widths[0] if widths else 1
            name = f"{group}.{term}"
            channels = observation_channel_names(group, term, width)
            blocks.append(ObservationBlock(name=name, channels=channels))
    return tuple(blocks)


class EpisodeRecorder:
    """Collects finished episodes from a vectorised environment.

    Args:
        env: The built environment, after its first reset.
        fps: Control rate of the loop that drives it [Hz]. Taken rather than guessed: it is
            ``1 / (sim.dt * decimation)``, and a dataset whose timestamps are wrong is a dataset a policy trains on at
            the wrong speed.
        task: Task description written into every episode.
        robot_name: Name recorded for the robot.
        arm_name: Channel prefix for the arm.
        record_ee: Whether to read tool poses and evaluate forward kinematics. Off produces episodes that cannot be
            exported in the End-Effector space - which the export refuses rather than approximating.
        tool_bodies: Body names averaged for the tool point.
        orientation_body: Body name whose orientation is the tool's.
        observe_groups: Observation groups to record alongside the robot state, in order. Empty records no
            observation, which produces a dataset no policy can be trained on.
        record_scene: Whether to read the scene's own body poses, one ``(num_envs, 7)`` world pose per body. That is
            what a recording needs to be *replayed*: the poses written back into a rebuilt scene and the kinematics run
            forward draw the recorded geometry again, with no physics (`docs/11-recording` §9). On by default because it
            is 56 bytes per environment per step against a frame's 25.7 kB, and a collection nobody asked to be
            replayable is still one somebody may want to re-render.
        sink: A second consumer of the same rows, if one is wanted. Anything with ``log_row(snapshot)``,
            ``log_episodes(events)`` and ``discard(env_id)`` will do, and :class:`recording.RunRecorder` has exactly
            those three. The point of the seam is that one read of the environment feeds both the in-memory buffer and
            the recording, so nothing ever has a second definition of what a step's state is.

    Raises:
        ValueError: If a declared group is not one the environment publishes, or is published as a dict of terms
            rather than as one concatenated vector, naming what the environment does have.

    Attributes:
        groups: The observation groups recorded, in column order.
        observation_blocks: What those columns are, one block per term [-]; empty when none are recorded.
        fk: The forward-kinematics query, or ``None`` when tool poses were not asked for.
        robot: The :class:`~export.episode.RobotSpec` read off the built articulation.
        scene_bodies: The scene's own bodies whose pose is recorded, in the order they are written [-]; empty when
            nothing was asked for. A recording is opened with these, so the two cannot disagree about which bodies a
            replay will look for.
    """

    def __init__(
        self,
        env: Any,
        *,
        fps: float,
        task: str = "",
        robot_name: str = "franka_panda",
        arm_name: str = "arm",
        record_ee: bool = True,
        tool_bodies: Sequence[str] = TOOL_BODIES,
        orientation_body: str = ORIENTATION_BODY,
        observe_groups: Sequence[str] = (),
        record_scene: bool = True,
        sink: Any = None,
    ) -> None:
        robot = env.scene["robot"]
        profile=getattr(env,"robot_profile",None)
        tool_offset=(0.,0.,0.)
        if profile is not None:
            if robot_name=="franka_panda":robot_name=profile.name
            if tuple(tool_bodies)==TOOL_BODIES:
                tool_bodies=profile.finger_bodies
                tool_offset=profile.tool_local_offset
            if orientation_body==ORIENTATION_BODY:orientation_body=profile.hand_body
        joint_names = list(robot.root_view.joint_names)
        self.arm_ids = tuple(int(i) for i in env.arm_joint_ids)
        self.finger_ids = tuple(int(i) for i in env.finger_joint_ids)
        arm_names = tuple(joint_names[i] for i in self.arm_ids)
        finger_names = tuple(joint_names[i] for i in self.finger_ids)
        self.groups: tuple[str, ...] = tuple(str(name) for name in observe_groups)
        self.observation_blocks = blocks_for_groups(env, self.groups)
        self.scene_bodies: tuple[str, ...] = scene_body_names(env) if record_scene else ()
        self.scene_joints={name:tuple(asset.joint_names)
            for name,asset in (getattr(env.scene,"articulations",{}) or {}).items()
            if record_scene and len(asset.joint_names)>0}

        # The gripper's *command* channels are the action columns the arm terms do not own. That is a fact about how
        # the task composes its action terms - arm first, then gripper - and it is stated here rather than derived,
        # because deriving it would mean reaching into the action manager's private ordering. A bimanual task supplies
        # its own recorder: the exporter needs no change for it, only one :class:`~export.episode.ArmSpec` per arm.
        total = int(env.action_manager.total_action_dim)
        command_columns = tuple(range(len(self.arm_ids), total))
        command_names = tuple(
            "gripper" if len(command_columns) == 1 else f"gripper{i}" for i in range(len(command_columns))
        )

        self.robot = RobotSpec(
            name=robot_name,
            arms=(
                ArmSpec(
                    name=arm_name,
                    joint_names=arm_names,
                    gripper_joint_names=finger_names,
                    gripper_command_names=command_names,
                    ee_body=orientation_body,
                ),
            ),
        )
        self._command_columns = command_columns
        self._robot_asset = robot
        self._body_names = list(robot.root_view.body_names)
        self._tool_rows = tuple(self._body_names.index(name) for name in tool_bodies)
        self._orientation_row = self._body_names.index(orientation_body)
        from sensetwin.robots.kinematics import ToolPoint
        self._tool_point=ToolPoint("recorded tool",self._tool_rows,self._tool_rows,tool_offset)
        self.fk = (
            ForwardKinematics.bind(
                robot, joint_names=arm_names, tool_bodies=tool_bodies, orientation_body=orientation_body,
                tool_local_offset=tool_offset
            )
            if record_ee
            else None
        )
        self.recorder = TrajectoryRecorder(
            self.robot, fps=fps, task=task, observation_blocks=self.observation_blocks
        )
        self.sink = sink
        self._rows = 0
        self._state: dict[str, np.ndarray | None] | None = None

    def attach(self, sink: Any) -> None:
        """Adds a second consumer of the rows from here on.

        Separate from the constructor because a recording is built *from* this recorder — it needs the robot and the
        observation blocks this one read off the environment — so the two cannot both be given to each other at once.
        Attaching after a step has been taken is refused rather than allowed to desynchronise: a recording counts the
        rows it is given, and an episode's length is checked against that count.

        Args:
            sink: Anything with ``log_row(snapshot)``, ``log_episodes(events)`` and ``discard(env_id)``.

        Raises:
            RuntimeError: If a step has already been recorded.
        """
        if self._rows:
            raise RuntimeError(
                f"{self._rows} step(s) have already been taken, so a second consumer attached now would hold a "
                f"recording that starts in the middle of an episode"
            )
        self.sink = sink

    @property
    def episodes(self) -> tuple[Episode, ...]:
        """Episodes closed so far, in the order they finished."""
        return self.recorder.episodes

    @property
    def pending(self) -> dict[int, int]:
        """Environment index to the number of steps buffered for it [-]. """
        return self.recorder.pending

    def before_step(self, env: Any) -> None:
        """Takes the measured channels, before the environment is stepped.

        Args:
            env: The environment, about to be stepped.
        """
        data = env.scene["robot"].data
        joints = data.joint_pos.torch
        state_joint = joints[:, list(self.arm_ids)].detach().to("cpu").numpy().astype(np.float32)
        state_gripper = joints[:, list(self.finger_ids)].detach().to("cpu").numpy().astype(np.float32)
        ee_state = self._tool_poses() if self.fk is not None else None
        self._state = {
            "state_joint": state_joint,
            "state_gripper": state_gripper,
            "ee_state": ee_state,
            "observation": self._observations(env),
            "scene_pose": self._scene_poses(env),
            "scene_joint": {name:env.scene[name].data.joint_pos.torch.detach().cpu().numpy().copy()
                            for name in self.scene_joints},
        }

    def after_step(self, env: Any, actions: torch.Tensor) -> None:
        """Takes the commanded channels and buffers one step for every environment.

        Args:
            env: The environment, just stepped.
            actions: The ``(num_envs, action_dim)`` action tensor that was passed to it.
        """
        if self._state is None:
            raise RuntimeError("after_step was called without a before_step; the row would have no state")
        target = env.scene["robot"].data.joint_pos_target.torch[:, list(self.arm_ids)]
        action_joint = target.detach().to("cpu").numpy().astype(np.float32)
        columns = list(self._command_columns)
        action_gripper = actions[:, columns].detach().to("cpu").numpy().astype(np.float32)
        ee_action = self.fk.evaluate_numpy(target) if self.fk is not None else None
        snapshot = BatchStep(
            env_ids=np.arange(int(env.num_envs), dtype=np.int64),
            joint_position=self._state["state_joint"],
            gripper_position=self._state["state_gripper"],
            action_joint=action_joint,
            action_gripper=action_gripper,
            ee_state=self._state["ee_state"],
            ee_action=ee_action,
            observation=self._state["observation"],
            observation_blocks=self.observation_blocks if self.groups else (),
            scene_pose=self._state["scene_pose"],
            scene_joint=self._state["scene_joint"],
        )
        self.recorder.observe(snapshot)
        if self.sink is not None:
            # The same row, handed on as it is: the recording is the second consumer of one read of the environment, so
            # the two cannot disagree about what a step's state was.
            self.sink.log_row(snapshot)
        self._rows += 1
        self._state = None

    def close(self, env_id: int, *, success: bool, extra: Mapping[str, Any] | None = None) -> Episode | None:
        """Closes an environment's episode.

        Args:
            env_id: Environment index.
            success: Whether the task's own predicate latched.
            extra: Anything else worth keeping per episode.

        Returns:
            The episode, or ``None`` when nothing was buffered for that environment.
        """
        episode = self.recorder.close(env_id, success=success, extra=extra)
        if episode is not None and self.sink is not None:
            self.sink.log_episodes(
                [
                    EpisodeEvent(
                        env_id=int(env_id),
                        index=episode.index,
                        length=episode.length,
                        success=episode.success,
                        extra=dict(episode.extra),
                    )
                ]
            )
        return episode

    def discard(self, env_id: int) -> None:
        """Throws away an environment's buffer without recording an episode.

        Args:
            env_id: Environment index.
        """
        self.recorder.discard(env_id)
        if self.sink is not None:
            # The rows already logged for that environment belong to no episode now, and the recording's own count of
            # them has to be reset with the buffer's, or the next episode's length would disagree with it.
            self.sink.discard(env_id)

    def _observations(self, env: Any) -> np.ndarray | None:
        """Returns the declared observation groups concatenated, or ``None`` when none are declared.

        The environment's own buffer first, and a computation only when it is not there. Both branches are the same
        numbers - the buffer *is* the result of the computation the last step ended with, and no physics runs between
        that step and this read - but the buffer is the one a model was handed, so taking it is what makes "the column
        this dataset records" and "the column this policy sees" one thing rather than two that agree.

        Args:
            env: The environment, about to be stepped.

        Returns:
            ``(num_envs, D)`` float32 on the CPU, or ``None``.

        Raises:
            ValueError: If a group arrives as a dict of terms rather than as one vector - the recorder's columns are a
                concatenation, and there is nothing to concatenate a dict into.
        """
        if not self.groups:
            return None
        buffer = getattr(env, "obs_buf", None) or {}
        parts: list[torch.Tensor] = []
        for group in self.groups:
            values = buffer.get(group)
            if values is None:
                values = env.observation_manager.compute_group(group)
            if isinstance(values, dict):
                raise ValueError(
                    f"observation group {group!r} arrived as {sorted(values)} rather than as one vector; a recorded "
                    f"observation is a concatenation of groups, so every group has to concatenate its terms"
                )
            if not isinstance(values, torch.Tensor):
                values = torch.as_tensor(np.asarray(values))
            parts.append(values.detach().to(device="cpu", dtype=torch.float32))
        return torch.cat(parts, dim=-1).numpy().astype(np.float32)

    def _scene_poses(self, env: Any) -> dict[str, np.ndarray] | None:
        """Returns where every body of the scene is, or ``None`` when this recorder was not asked for them.

        Args:
            env: The environment, before it is stepped.

        Returns:
            Body name to ``(num_envs, 7)`` float32 world pose, or ``None`` when no body is recorded.
        """
        if not self.scene_bodies:
            return None
        return {name: body_pose(env, name) for name in self.scene_bodies}

    def _tool_poses(self) -> np.ndarray:
        """Returns the measured tool poses for every environment.

        Returns:
            ``(num_envs, 1, 7)`` position then ``(x, y, z, w)``, taken from the simulator's own link poses.
        """
        poses = self._robot_asset.data.body_link_pose_w.torch
        position = self._tool_point.position(poses)
        rotation = poses[:, self._orientation_row, 3:7]
        return torch.cat([position, rotation], dim=-1).detach().to("cpu").numpy().astype(np.float32)[:, None, :]
