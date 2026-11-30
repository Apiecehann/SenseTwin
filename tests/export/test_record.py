"""The collection step: per-step snapshots in, per-episode arrays out.

What is worth testing here is the *pairing* and the accounting, not the stacking. The pairing is the property the
dataset's meaning rests on - a row is the state an action was chosen from plus that action - and the accounting is
what makes a training set trustworthy: an environment that is closed with nothing buffered must produce no episode,
and an episode's length must be the number of snapshots taken for it rather than a number the environment reports.
"""

from __future__ import annotations

import numpy as np
import pytest

from export.episode import ArmSpec, ExportError, RobotSpec
from export.record import BatchStep, TrajectoryRecorder


def _robot(arms: int = 1) -> RobotSpec:
    return RobotSpec(
        name="test",
        arms=tuple(
            ArmSpec(
                name=f"arm{i}",
                joint_names=tuple(f"arm{i}_joint{j}" for j in range(3)),
                gripper_joint_names=(f"arm{i}_finger",),
                gripper_command_names=("gripper",),
                ee_body=f"arm{i}_hand",
            )
            for i in range(arms)
        ),
    )


def _step(env_ids: list[int], joints: np.ndarray, actions: np.ndarray, *, ee: bool = True, arms: int = 1) -> BatchStep:
    """Builds one snapshot; only the channels a test is about are given values."""
    count = len(env_ids)
    return BatchStep(
        env_ids=np.asarray(env_ids, dtype=np.int64),
        joint_position=joints,
        gripper_position=np.zeros((count, 1), dtype=np.float32),
        action_joint=actions,
        action_gripper=np.zeros((count, 1), dtype=np.float32),
        ee_state=np.zeros((count, arms, 7), dtype=np.float32) if ee else None,
        ee_action=np.zeros((count, arms, 7), dtype=np.float32) if ee else None,
    )


def test_an_episode_holds_every_step_it_was_observed_for():
    recorder = TrajectoryRecorder(_robot(), fps=30.0, task="demo")
    for step in range(7):
        recorder.observe(_step([0], np.full((1, 3), float(step)), np.full((1, 3), float(step) + 0.5)))
    episode = recorder.close(0, success=True)

    assert episode is not None
    assert episode.length == 7
    assert episode.index == 0
    assert episode.task == "demo"
    # The row is (state, action) at the same step: the state the action was chosen from, not the one it produced.
    np.testing.assert_allclose(episode.state_joint[:, 0], np.arange(7, dtype=np.float32))
    np.testing.assert_allclose(episode.action_joint[:, 0], np.arange(7, dtype=np.float32) + 0.5)


def test_two_environments_keep_separate_buffers_and_do_not_bleed_into_each_other():
    recorder = TrajectoryRecorder(_robot(), fps=30.0)
    recorder.observe(
        _step([3, 5], np.array([[1.0, 0.0, 0.0], [9.0, 0.0, 0.0]]), np.zeros((2, 3), dtype=np.float32))
    )
    recorder.observe(_step([5], np.array([[9.5, 0.0, 0.0]]), np.zeros((1, 3), dtype=np.float32)))

    assert recorder.pending == {3: 1, 5: 2}
    first = recorder.close(3, success=False)
    second = recorder.close(5, success=True)
    assert first is not None and second is not None
    assert first.length == 1 and second.length == 2
    np.testing.assert_allclose(second.state_joint[:, 0], [9.0, 9.5])
    # Closing one environment must not disturb what is buffered for another.
    assert recorder.pending == {}


def test_an_environment_closed_with_nothing_buffered_produces_no_episode():
    """A reset that happens before a step was ever observed is not an episode, and an empty one would be a lie."""
    recorder = TrajectoryRecorder(_robot(), fps=30.0)
    assert recorder.close(0, success=True) is None
    assert recorder.episodes == ()

    recorder.observe(_step([0, 1], np.zeros((2, 3), dtype=np.float32), np.zeros((2, 3), dtype=np.float32)))
    recorder.discard(1)
    assert recorder.close(1, success=True) is None
    assert recorder.close(0, success=True) is not None
    assert len(recorder.episodes) == 1


def test_indices_count_only_recorded_episodes():
    """A discarded buffer must not consume an index, or a dataset's episode numbers would have gaps."""
    recorder = TrajectoryRecorder(_robot(), fps=30.0)
    recorder.observe(_step([0], np.zeros((1, 3), dtype=np.float32), np.zeros((1, 3), dtype=np.float32)))
    recorder.observe(_step([1], np.zeros((1, 3), dtype=np.float32), np.zeros((1, 3), dtype=np.float32)))
    recorder.discard(0)
    kept = recorder.close(1, success=False)
    assert kept is not None and kept.index == 0


def test_a_recording_without_tool_poses_says_so_rather_than_inventing_them():
    recorder = TrajectoryRecorder(_robot(), fps=30.0)
    recorder.observe(
        _step([0], np.zeros((1, 3), dtype=np.float32), np.zeros((1, 3), dtype=np.float32), ee=False)
    )
    episode = recorder.close(0, success=False)
    assert episode is not None
    assert not episode.has_ee
    assert episode.ee_state is None and episode.ee_action is None


def test_a_snapshot_whose_arrays_disagree_on_the_environment_count_is_refused():
    with pytest.raises(ExportError, match="where there are 2 environments"):
        BatchStep(
            env_ids=np.array([0, 1], dtype=np.int64),
            joint_position=np.zeros((1, 3), dtype=np.float32),
            gripper_position=np.zeros((2, 1), dtype=np.float32),
            action_joint=np.zeros((2, 3), dtype=np.float32),
            action_gripper=np.zeros((2, 1), dtype=np.float32),
        )


def test_a_snapshot_whose_scene_pose_has_the_wrong_environment_count_is_refused():
    with pytest.raises(ExportError, match="scene_pose\\['table'\\].*where there are 2 environments"):
        BatchStep(
            env_ids=np.array([0, 1], dtype=np.int64),
            joint_position=np.zeros((2, 3), dtype=np.float32),
            gripper_position=np.zeros((2, 1), dtype=np.float32),
            action_joint=np.zeros((2, 3), dtype=np.float32),
            action_gripper=np.zeros((2, 1), dtype=np.float32),
            scene_pose={"table": np.zeros((3, 7), dtype=np.float32)},
        )


def test_a_snapshot_whose_scene_pose_is_not_a_pose_at_all_is_refused():
    with pytest.raises(ExportError, match="scene_pose\\['robot'\\]"):
        BatchStep(
            env_ids=np.array([0, 1], dtype=np.int64),
            joint_position=np.zeros((2, 3), dtype=np.float32),
            gripper_position=np.zeros((2, 1), dtype=np.float32),
            action_joint=np.zeros((2, 3), dtype=np.float32),
            action_gripper=np.zeros((2, 1), dtype=np.float32),
            scene_pose={"robot": np.zeros((2,), dtype=np.float32)},
        )


def test_the_scene_poses_are_not_part_of_an_episode():
    """The dataset takes the state, the action and the observation; a replayed renderer is what takes these."""
    step = BatchStep(
        env_ids=np.array([0], dtype=np.int64),
        joint_position=np.zeros((1, 3), dtype=np.float32),
        gripper_position=np.zeros((1, 1), dtype=np.float32),
        action_joint=np.zeros((1, 3), dtype=np.float32),
        action_gripper=np.zeros((1, 1), dtype=np.float32),
        scene_pose={"table": np.zeros((1, 7), dtype=np.float32)},
    )
    assert "scene_pose" not in step.for_row(0)

    recorder = TrajectoryRecorder(_robot(), fps=30.0, task="demo")
    recorder.observe(step)
    episode = recorder.close(0, success=True)
    assert episode is not None and episode.length == 1
    assert not hasattr(episode, "scene_pose")


def test_a_two_armed_robot_records_both_arms_in_one_episode():
    """The exporter is two-arm capable from the container up; this is that container being given two arms."""
    recorder = TrajectoryRecorder(_robot(arms=2), fps=30.0)
    recorder.observe(
        _step([0], np.zeros((1, 6), dtype=np.float32), np.zeros((1, 6), dtype=np.float32), arms=2)
    )
    episode = recorder.close(0, success=False)
    assert episode is not None
    assert episode.arm_count == 2
    assert episode.state_joint.shape == (1, 6)
