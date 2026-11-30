"""A recording into episodes: the projection that makes a run a training dataset.

The test this file exists for is the **equivalence**: the same rows, fed once to the in-memory buffer and once to the
recorder, must produce the same :class:`~export.dataset.Dataset`. That is the whole claim of the refactor — the file is
the archive and the dataset is a reading of it — and it is checkable without a simulator, which is why it is here rather
than in an integration test. The rest pins the parts of the projection that are easy to get wrong and impossible to see:
which rows an episode is, what happens to the rows no episode claimed, and the two ways a recording can disagree with
itself.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rerun")

from export.dataset import build_dataset  # noqa: E402
from export.episode import ArmSpec, ExportError, ObservationBlock, RobotSpec  # noqa: E402
from export.readers.recording import (  # noqa: E402
    dataset_from_recording,
    dataset_of,
    episodes_from_recording,
    episodes_of,
)
from export.record import BatchStep, TrajectoryRecorder  # noqa: E402
from export.representations import ActionRepresentation  # noqa: E402
from export.spaces import ActionSpace  # noqa: E402
from recording import EpisodeEvent, RunRecorder, read_recording  # noqa: E402
from recording.schema import (  # noqa: E402
    ACTION_GRIPPER,
    ACTION_JOINT,
    ACTION_POSE,
    EPISODE_ROW,
    STATE_GRIPPER,
    STATE_JOINT,
    STATE_POSE,
    build_schema,
)

ENVS = 3
JOINTS = 2
FINGERS = 2
BLOCKS = (
    ObservationBlock(name="privileged.cup_pos_in_base", channels=("x", "y", "z")),
    ObservationBlock(name="policy.side_command", channels=("side",)),
)
STEPS = 6
CLOSINGS = ((3, 0, 4), (5, 2, 6))  # (step, environment, length)
TASK = "unit-task"


def _robot() -> RobotSpec:
    return RobotSpec(
        name="test",
        arms=(
            ArmSpec(
                name="arm",
                joint_names=tuple(f"joint{i}" for i in range(JOINTS)),
                gripper_joint_names=tuple(f"finger{i}" for i in range(FINGERS)),
                gripper_command_names=("gripper",),
                ee_body="hand",
            ),
        ),
    )


def _step(step: int, *, ee: bool, observation: bool) -> BatchStep:
    """One step whose every channel says which environment and step it came from."""
    return BatchStep(
        env_ids=np.arange(ENVS, dtype=np.int64),
        joint_position=np.arange(ENVS * JOINTS, dtype=np.float32).reshape(ENVS, JOINTS) + step * 0.25,
        gripper_position=np.arange(ENVS * FINGERS, dtype=np.float32).reshape(ENVS, FINGERS) + step * 0.5,
        action_joint=np.arange(ENVS * JOINTS, dtype=np.float32).reshape(ENVS, JOINTS) - step * 0.125,
        action_gripper=np.full((ENVS, 1), step * 0.75, dtype=np.float32),
        ee_state=(
            np.arange(ENVS * 7, dtype=np.float32).reshape(ENVS, 1, 7) + step if ee else None
        ),
        ee_action=(np.arange(ENVS * 7, dtype=np.float32).reshape(ENVS, 1, 7) - step if ee else None),
        observation=(
            np.arange(ENVS * 4, dtype=np.float32).reshape(ENVS, 4) + step * 0.1 if observation else None
        ),
        observation_blocks=BLOCKS if observation else (),
    )


def _closings() -> list[tuple[int, EpisodeEvent]]:
    """The closings as ``(step, event)`` pairs, with indices assigned in the order they close."""
    return [
        (
            step,
            EpisodeEvent(env_id=env, index=index, length=length, success=index % 2 == 0, extra={"steps": length}),
        )
        for index, (step, env, length) in enumerate(CLOSINGS)
    ]


def _memory(*, ee: bool = True, observation: bool = True) -> tuple:
    """The same steps through the in-memory path, returning its episodes and robot."""
    robot = _robot()
    recorder = TrajectoryRecorder(
        robot, fps=30.0, task=TASK, observation_blocks=BLOCKS if observation else ()
    )
    for step in range(STEPS):
        recorder.observe(_step(step, ee=ee, observation=observation))
        for at, event in _closings():
            if at == step:
                recorder.close(event.env_id, success=event.success, extra=event.extra)
    return recorder.episodes, robot


def _recording(
    root: Path, *, ee: bool = True, observation: bool = True, discarded: int = 0
) -> Path:
    """The same steps through the recorder, returning the file."""
    recorder = RunRecorder(
        root / "recording.rrd",
        robot=_robot(),
        fps=30.0,
        num_envs=ENVS,
        task=TASK,
        observation_blocks=BLOCKS if observation else (),
        record_ee=ee,
        identity={"run_id": "unit", "task_id": "unit-task", "spec_hash": "abc123"},
    )
    for step in range(STEPS):
        recorder.log_row(_step(step, ee=ee, observation=observation))
        if discarded and step == 0:
            recorder.discard(discarded)
        recorder.log_episodes([event for at, event in _closings() if at == step])
    recorder.close()
    return root / "recording.rrd"


# ------------------------------------------------------------------ the equivalence


def test_the_same_rows_through_memory_and_through_the_file_make_the_same_dataset(tmp_path: Path) -> None:
    episodes, robot = _memory()
    path = _recording(tmp_path)
    from_file = dataset_from_recording(path, ActionSpace.JOINT, ActionRepresentation.ABSOLUTE)
    from_memory = build_dataset(episodes, robot, ActionSpace.JOINT, ActionRepresentation.ABSOLUTE)

    assert from_file.num_episodes == from_memory.num_episodes == len(CLOSINGS)
    assert from_file.num_frames == from_memory.num_frames
    assert from_file.state_layout == from_memory.state_layout
    assert from_file.action_layout == from_memory.action_layout
    assert from_file.reconstruction == from_memory.reconstruction
    assert from_file.tasks == from_memory.tasks == (TASK,)
    # The provenance is the one field that *should* differ: the file adds what it is and what it held.
    memory_dict = from_memory.to_dict()
    file_dict = from_file.to_dict()
    assert file_dict.pop("source")["recording"] == "recording.rrd"
    assert memory_dict.pop("source") == {}
    assert file_dict == memory_dict

    for left, right in zip(from_file.rows, from_memory.rows, strict=True):
        assert (left.index, left.length, left.success, left.task) == (
            right.index,
            right.length,
            right.success,
            right.task,
        )
        np.testing.assert_array_equal(left.state, right.state)
        np.testing.assert_array_equal(left.action, right.action)
        np.testing.assert_array_equal(left.timestamp, right.timestamp)
        assert left.extra == right.extra


def test_every_space_and_representation_closes_through_the_file(tmp_path: Path) -> None:
    """The projection is a *source* of episodes, so every layer above it works on it unchanged."""
    path = _recording(tmp_path)
    for space in ActionSpace:
        for representation in ActionRepresentation:
            dataset = dataset_from_recording(path, space, representation, chunk_size=2)
            assert dataset.num_episodes == len(CLOSINGS)
            assert dataset.space == space and dataset.representation == representation


def test_reading_the_file_twice_gives_the_same_dataset(tmp_path: Path) -> None:
    path = _recording(tmp_path)
    recording = read_recording(path)
    first = dataset_of(recording, ActionSpace.JOINT, ActionRepresentation.ABSOLUTE)
    second = dataset_of(recording, ActionSpace.JOINT, ActionRepresentation.ABSOLUTE)
    assert first.to_dict() == second.to_dict()
    np.testing.assert_array_equal(first.rows[0].state, second.rows[0].state)


# ------------------------------------------------------------------ what an episode is


def test_an_episode_holds_its_own_environment_s_rows(tmp_path: Path) -> None:
    path = _recording(tmp_path)
    episodes = episodes_from_recording(path)

    first, second = episodes
    assert (first.index, first.length, first.success) == (0, 4, True)
    assert (second.index, second.length, second.success) == (1, 6, False)
    # env 0's episode is rows 0..3 of environment 0; env 2's is rows 0..5 of environment 2.
    np.testing.assert_allclose(first.state_joint[:, 0], np.arange(4) * 0.25)
    np.testing.assert_allclose(second.state_joint[:, 0], 2 * JOINTS + np.arange(6) * 0.25)
    np.testing.assert_allclose(first.action_gripper[:, 0], np.arange(4) * 0.75)
    assert first.extra == {"steps": 4}


def test_tool_poses_come_back_one_pose_per_arm(tmp_path: Path) -> None:
    path = _recording(tmp_path)
    episode = episodes_from_recording(path)[0]
    assert episode.ee_state is not None and episode.ee_action is not None
    assert episode.ee_state.shape == (4, 1, 7)
    np.testing.assert_allclose(episode.ee_state[2, 0], np.arange(7, dtype=np.float32) + 2)

    without = _recording(tmp_path / "no-ee", ee=False)
    plain = episodes_from_recording(without)[0]
    assert plain.ee_state is None and plain.ee_action is None
    assert not plain.has_ee


def test_the_observation_comes_back_one_block_per_term(tmp_path: Path) -> None:
    path = _recording(tmp_path)
    episode = episodes_from_recording(path)[0]
    assert [block.name for block in episode.observation_blocks] == [
        "privileged.cup_pos_in_base",
        "policy.side_command",
    ]
    assert episode.observation.shape == (4, 4)
    np.testing.assert_allclose(episode.observation[:, 3], np.arange(4) * 0.1 + 3)
    # Which is the difference the observation makes: the robot's own state is nine channels and knows nothing of the task.
    assert episode.observation is not None and not np.allclose(episode.observation[:, 3], episode.state_joint[:, 0])


def test_rows_no_episode_claimed_are_dropped_and_counted(tmp_path: Path) -> None:
    """A discarded buffer's rows belong to no episode, so they are not in the dataset and the manifest says how many."""
    path = _recording(tmp_path, discarded=1)
    recording = read_recording(path)
    episodes = episodes_of(recording)
    dataset = dataset_of(recording, ActionSpace.JOINT, ActionRepresentation.ABSOLUTE)

    claimed = sum(length for _, _, length in CLOSINGS)
    assert len(episodes) == len(CLOSINGS)
    assert dataset.source["orphan_rows"] == ENVS * STEPS - claimed
    # And the discard did not shift anything: env 2's episode still starts at its own row 0.
    np.testing.assert_allclose(episodes[1].state_joint[0, 0], 2 * JOINTS)


# ------------------------------------------------------------------ what the conversion refuses


def test_a_recording_with_no_episodes_is_refused(tmp_path: Path) -> None:
    recorder = RunRecorder(
        tmp_path / "empty.rrd", robot=_robot(), fps=30.0, num_envs=ENVS, task=TASK, record_ee=False
    )
    for step in range(2):
        recorder.log_row(_step(step, ee=False, observation=False))
    recorder.close()
    with pytest.raises(ExportError, match="at least one episode"):
        dataset_from_recording(tmp_path / "empty.rrd", ActionSpace.JOINT, ActionRepresentation.ABSOLUTE)


def test_an_episode_whose_rows_disagree_with_its_length_is_refused(tmp_path: Path) -> None:
    """The two halves of a recording — the closing line and the row column — have to describe the same episode."""
    path = _handmade(
        tmp_path / "wrong-rows.rrd",
        within=[5.0, 6.0, 7.0],
        events={2: [{"env_id": 0, "index": 0, "length": 3, "success": True}]},
    )
    with pytest.raises(ExportError, match="two halves disagree"):
        episodes_from_recording(path)


def test_episodes_out_of_index_order_are_refused(tmp_path: Path) -> None:
    """Two episodes closing at one step arrive in one row, and their indices have to be the order they closed in."""
    path = _handmade(
        tmp_path / "out-of-order.rrd",
        within=[0.0, 1.0, 2.0],
        events={
            2: [
                {"env_id": 0, "index": 1, "length": 3, "success": True},
                {"env_id": 0, "index": 0, "length": 3, "success": True},
            ]
        },
    )
    with pytest.raises(ExportError, match="not in index order"):
        episodes_from_recording(path)


def _handmade(path: Path, *, within: list[float], events: dict[int, list[dict]]) -> Path:
    """Writes a recording by hand, so a reader can be handed a file no recorder would have produced.

    Args:
        path: File to write.
        within: One value per row for the index-within-episode column.
        events: Step index to the episode closing lines written at that step, as one row.

    Returns:
        The path.
    """
    import rerun as rr

    schema = build_schema(_robot(), fps=30.0, num_envs=1, task=TASK, record_ee=False)
    stream = rr.RecordingStream("handmade", recording_id="handmade")
    stream.save(str(path))
    stream.log("run/schema", rr.TextDocument(json.dumps(schema.to_dict())), static=True)
    for step, value in enumerate(within):
        stream.set_time("step", sequence=step)
        for channel, width in (
            (STATE_JOINT, JOINTS),
            (STATE_GRIPPER, FINGERS),
            (ACTION_JOINT, JOINTS),
            (ACTION_GRIPPER, 1),
        ):
            stream.log(channel, rr.Scalars([float(step)] * width))
        stream.log(EPISODE_ROW, rr.Scalars([value]))
        if step in events:
            stream.log("episodes/event", rr.TextLog([json.dumps(event) for event in events[step]]))
    stream.flush()
    stream.disconnect()
    return path


# ------------------------------------------------------------------ which episodes a dataset is made of


def test_a_selection_keeps_the_episodes_that_solved_the_task(tmp_path: Path) -> None:
    """`successful_only` drops the demonstrations that missed the goal, and the dataset says what it kept.

    The fixture's two episodes are one of each (`_closings` gives the even indices success), so the claim is checkable
    without a simulator: a training set is usually the successful half of a wave, and which half it was is provenance.
    """
    path = _recording(tmp_path)
    dataset = dataset_from_recording(path, ActionSpace.JOINT, ActionRepresentation.ABSOLUTE, successful_only=True)

    assert [row.index for row in dataset.rows] == [0]
    assert all(row.success for row in dataset.rows)
    assert dataset.source["episodes"] == 1
    assert dataset.source["selection"] == {"successful_only": True, "limit": None, "recorded": 2, "kept": 1}


def test_a_limit_keeps_the_first_n_of_the_selection(tmp_path: Path) -> None:
    """The limit is applied to the *selected* episodes, in the order they closed, and not to the recording."""
    path = _recording(tmp_path)
    first = dataset_from_recording(path, ActionSpace.JOINT, ActionRepresentation.ABSOLUTE, limit=1)
    assert [row.index for row in first.rows] == [0]
    assert first.source["selection"] == {"successful_only": False, "limit": 1, "recorded": 2, "kept": 1}

    # The limit alone does not ask whether an episode succeeded - the second episode is the one that did not - and the
    # two flags together are "the first one that solved it", which is the same episode here.
    both = dataset_from_recording(
        path, ActionSpace.JOINT, ActionRepresentation.ABSOLUTE, successful_only=True, limit=2
    )
    assert [row.index for row in both.rows] == [0]
    assert both.source["selection"]["recorded"] == 2 and both.source["selection"]["kept"] == 1


def test_a_selection_that_keeps_nothing_is_refused(tmp_path: Path) -> None:
    """An empty selection is a refusal and not a dataset with no rows: the recording itself held an episode."""
    path = _handmade(
        tmp_path / "no-success.rrd",
        within=[0.0, 1.0, 2.0],
        events={2: [{"env_id": 0, "index": 0, "length": 3, "success": False}]},
    )
    with pytest.raises(ExportError, match="none of them survived"):
        episodes_from_recording(path, successful_only=True)


def test_a_limit_of_zero_is_refused(tmp_path: Path) -> None:
    """`--limit 0` is a selection that keeps nothing by construction, which is a usage error and not an empty dataset."""
    path = _recording(tmp_path)
    with pytest.raises(ExportError, match="at least one episode"):
        episodes_from_recording(path, limit=0)


def test_the_measurement_travels_with_the_dataset(tmp_path: Path) -> None:
    """The residual and the provenance are in the file, so a dataset says what it is without being asked."""
    path = _recording(tmp_path)
    dataset = dataset_from_recording(
        path, ActionSpace.EE, ActionRepresentation.RELATIVE, chunk_size=2, source={"spec_hash": "abc123"}
    )
    assert dataset.source["spec_hash"] == "abc123", "the caller's provenance travels with the recording's own"
    assert dataset.source["task_id"] == "unit-task"
    assert dataset.source["recording"] == "recording.rrd"
    assert dataset.source["rows"] == STEPS and dataset.source["episodes"] == len(CLOSINGS)
    assert dataset.source["orphan_rows"] == ENVS * STEPS - sum(length for _, _, length in CLOSINGS)
    assert dataset.chunk_size == 2
    assert set(dataset.reconstruction)


def test_the_observation_vocabulary_is_the_recording_s_own(tmp_path: Path) -> None:
    """A recording with no observation columns produces episodes with no observation, and says so by being buildable."""
    path = _recording(tmp_path, observation=False)
    episode = episodes_from_recording(path)[0]
    assert episode.observation is None and episode.observation_blocks == ()
    dataset = dataset_from_recording(path, ActionSpace.JOINT, ActionRepresentation.ABSOLUTE)
    assert dataset.state_dim == JOINTS + FINGERS
    assert not any(name.startswith("policy.") for name in dataset.state_layout.channel_names)


def test_every_recorded_channel_reaches_an_episode(tmp_path: Path) -> None:
    """If a channel is in the recording and no episode has it, the projection has dropped something silently."""
    path = _recording(tmp_path)
    recording = read_recording(path)
    episode = episodes_of(recording)[0]
    assert set(recording.channels) == {
        STATE_JOINT,
        STATE_GRIPPER,
        STATE_POSE,
        ACTION_JOINT,
        ACTION_GRIPPER,
        ACTION_POSE,
        *[f"observation/{block.name}" for block in BLOCKS],
    }
    assert recording.row_index is not None and recording.row_index.shape == (STEPS, ENVS, 1)
    assert episode.has_observation and episode.has_ee


def test_an_observation_channel_with_no_names_is_refused() -> None:
    """A recording whose observation is 27 unnamed columns is one no dataset could address a term of."""
    from recording.schema import ChannelSpec, ROLE_OBSERVATION, RunSchema

    schema = RunSchema(
        fps=30.0,
        num_envs=1,
        task=TASK,
        robot=_robot().to_dict(),
        channels=(
            ChannelSpec(path="observation/policy.cup", name="policy.cup", role=ROLE_OBSERVATION, width=3),
        ),
    )
    from export.readers.recording import observation_blocks

    with pytest.raises(ExportError, match="no channel names"):
        observation_blocks(schema)
