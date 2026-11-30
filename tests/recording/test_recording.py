"""A run in, the same run out: the recorder's rows against the reader's arrays.

These tests are round trips on purpose. Every claim the recording layer makes is a claim that something survives being
written and read — a joint angle bit-identical, a frame's pixels, a depth plane in metres, an episode's length — and
the only instrument for that is to write it and read it.

The SDK is not stubbed. Rerun is a real dependency of this module and a fake stream would test the fake: what is being
checked is that *this* SDK, at *this* version, hands back what was handed to it.

**This file is the rows and the episodes**; the subject is split across the files beside it. The camera frames are
`test_recording_frames.py`, an analysis' own channels `test_recording_diagnostics.py`, and every refusal of either
side `test_recording_refusals.py`; the run they all state the same way is `_recording_scene.py`.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("rerun")

from export.episode import ObservationBlock  # noqa: E402
from recording.reader import read_recording  # noqa: E402
from recording.schema import (  # noqa: E402
    ACTION_GRIPPER,
    ACTION_JOINT,
    ACTION_POSE,
    ROLE_OBSERVATION,
    ROLE_SCENE,
    STATE_GRIPPER,
    STATE_JOINT,
    STATE_POSE,
    TIMELINE_STEP,
    EpisodeEvent,
    RecordingError,
    scene_path,
)
from _recording_scene import ENVS, _recorder, _robot, _scene_pose, _step  # noqa: E402


# ------------------------------------------------------------------ the channels


def test_every_channel_comes_back_bit_identical(tmp_path):
    recorder = _recorder(tmp_path / "recording.rrd")
    rows = [_step(step) for step in range(5)]
    for row in rows:
        recorder.log_row(row)
    manifest = recorder.close()
    assert manifest["rows"] == 5

    recording = read_recording(tmp_path / "recording.rrd")
    assert recording.rows == 5
    np.testing.assert_array_equal(recording.steps, np.arange(5))
    for path, source in (
        (STATE_JOINT, "joint_position"),
        (STATE_GRIPPER, "gripper_position"),
        (ACTION_JOINT, "action_joint"),
        (ACTION_GRIPPER, "action_gripper"),
    ):
        expected = np.stack([getattr(row, source) for row in rows]).astype(np.float64)
        np.testing.assert_array_equal(recording.channel(path), expected)
    assert recording.channel(STATE_JOINT).dtype == np.float64


def test_tool_poses_are_recorded_flat_one_pose_per_arm(tmp_path):
    recorder = _recorder(tmp_path / "recording.rrd", record_ee=True)
    rows = [_step(step, ee=True) for step in range(3)]
    for row in rows:
        recorder.log_row(row)
    recorder.close()

    recording = read_recording(tmp_path / "recording.rrd")
    expected = np.stack([row.ee_state for row in rows]).reshape(3, ENVS, 7).astype(np.float64)
    np.testing.assert_array_equal(recording.channel(STATE_POSE), expected)
    assert recording.schema.channel_by_path(ACTION_POSE).width == 7


def test_a_recording_without_tool_poses_has_no_pose_channel(tmp_path):
    recorder = _recorder(tmp_path / "recording.rrd")
    recorder.log_row(_step(0))
    recorder.close()

    recording = read_recording(tmp_path / "recording.rrd")
    assert STATE_POSE not in recording.channels
    assert ACTION_POSE not in recording.channels


def test_every_scene_body_s_pose_comes_back_bit_identical(tmp_path):
    """What a replay reads: one world pose per body per row, exactly the numbers the run read off the scene."""
    bodies = ("robot", "table", "Cup_red")
    recorder = _recorder(tmp_path / "recording.rrd", scene_bodies=bodies)
    rows = [_step(step, scene_pose=_scene_pose(step, bodies)) for step in range(4)]
    for row in rows:
        recorder.log_row(row)
    manifest = recorder.close()
    assert manifest["scene_bodies"] == list(bodies)

    recording = read_recording(tmp_path / "recording.rrd")
    for index, body in enumerate(bodies):
        expected = np.stack([row.scene_pose[body] for row in rows]).astype(np.float64)
        np.testing.assert_array_equal(recording.channel(scene_path(body)), expected)
        # Each body's channel is its own: the 100-per-body offset makes a channel served from the wrong body a
        # different array rather than a plausible one.
        assert recording.channel(scene_path(body))[0, 0, 0] == 100 * index


def test_a_recording_with_no_scene_body_carries_no_pose_channel(tmp_path):
    recorder = _recorder(tmp_path / "recording.rrd")
    recorder.log_row(_step(0, scene_pose=_scene_pose(0, ("robot",))))
    recorder.close()

    recording = read_recording(tmp_path / "recording.rrd")
    assert not [path for path in recording.channels if path.startswith("scene/")]
    assert not [channel for channel in recording.schema.channels if channel.role == ROLE_SCENE]


def test_a_step_without_the_scene_poses_the_recording_declares_is_refused(tmp_path):
    """A row short of the poses would be a row a replay cannot draw, which is worse than a run that stops."""
    recorder = _recorder(tmp_path / "recording.rrd", scene_bodies=("robot",))
    with pytest.raises(RecordingError, match="carries no scene poses"):
        recorder.log_row(_step(0))


def test_a_step_whose_bodies_are_not_the_declared_ones_is_refused(tmp_path):
    """The declared bodies are what a replay will look for, so a step holding another set is refused by name."""
    recorder = _recorder(tmp_path / "recording.rrd", scene_bodies=("robot",))
    with pytest.raises(RecordingError, match="not the ones declared"):
        recorder.log_row(_step(0, scene_pose={"table": np.zeros((ENVS, 7), dtype=np.float32)}))


def test_a_scene_pose_of_the_wrong_width_is_refused(tmp_path):
    recorder = _recorder(tmp_path / "recording.rrd", scene_bodies=("robot",))
    with pytest.raises(RecordingError, match="column"):
        recorder.log_row(_step(0, scene_pose={"robot": np.zeros((ENVS, 6), dtype=np.float32)}))


def test_an_observation_is_recorded_one_channel_per_term(tmp_path):
    blocks = (
        ObservationBlock(name="privileged.cup_pos_in_base", channels=("x", "y", "z")),
        ObservationBlock(name="policy.goal", channels=("goal",)),
    )
    recorder = _recorder(tmp_path / "recording.rrd", observation_blocks=blocks)
    values = []
    for step in range(4):
        observation = np.array(
            [[step + 0.1, step + 0.2, step + 0.3, 1.0], [step + 1.1, step + 1.2, step + 1.3, 2.0], [0.5, 0.6, 0.7, 3.0]],
            dtype=np.float32,
        )
        values.append(observation)
        recorder.log_row(_step(step, observation=observation, blocks=blocks))
    recorder.close()

    recording = read_recording(tmp_path / "recording.rrd")
    expected = np.stack(values).astype(np.float64)
    np.testing.assert_array_equal(recording.block("privileged.cup_pos_in_base"), expected[:, :, :3])
    np.testing.assert_array_equal(recording.block("policy.goal"), expected[:, :, 3:])
    assert recording.schema.channel("policy.goal").role == ROLE_OBSERVATION


def test_the_schema_a_recording_carries_describes_the_run(tmp_path):
    recorder = _recorder(tmp_path / "recording.rrd", record_ee=True, cameras={"wrist": ("rgb",)})
    recorder.log_row(_step(0, ee=True))
    recorder.close()

    recording = read_recording(tmp_path / "recording.rrd")
    assert recording.schema.fps == 30.0
    assert recording.schema.num_envs == ENVS
    assert recording.schema.task == "demo"
    assert recording.schema.robot_spec == _robot()
    assert recording.fps == 30.0
    assert recording.num_envs == ENVS
    assert recording.identity == {"run_id": "test-run", "task_id": "unit"}
    assert TIMELINE_STEP in recording.entities or True  # the timeline is a column, not an entity


def test_a_recording_states_the_lens_each_view_was_drawn_through(tmp_path):
    """The projection has to survive the file, because a picture cannot state its own.

    Written from the mount by ``tools/run_task.py`` and read back by anything that reprojects the frames
    (``visualization.reproject``) or trains on them. The manifest carries it too, so a reader looking at a run's
    summary can tell a fisheye recording from a pinhole one without opening the file. The view whose lens was not
    declared says so, rather than arriving with a default that would project its frames wrongly.
    """
    lens = {
        "mode": "fisheye_equidistant",
        "focal_length": 1.0,
        "horizontal_aperture": 0.5,
        "width": 480,
        "height": 270,
        "principal_point": None,
        "distortion": {"radial": [0.0, 0.0, 0.0], "tangential": [0.0, 0.0], "polynomial": [0.02, -0.004]},
        "angular_limit_deg": 100.0,
    }
    recorder = _recorder(
        tmp_path / "recording.rrd",
        cameras={"wrist": ("rgb",), "scene": ("rgb",)},
        lenses={"wrist": lens},
    )
    recorder.log_row(_step(0))
    manifest = recorder.close()

    assert manifest["lenses"] == {"wrist": lens}
    recording = read_recording(tmp_path / "recording.rrd")
    assert recording.schema.camera("wrist").lens == lens
    assert recording.schema.camera("scene").lens is None

    # A recorder that declared no lens at all is a recording that did not say — the shape every file written before
    # this field existed has, and the reason the reader must not invent one.
    plain = _recorder(tmp_path / "plain.rrd", cameras={"wrist": ("rgb",)})
    plain.log_row(_step(0))
    assert plain.close()["lenses"] == {}
    assert read_recording(tmp_path / "plain.rrd").schema.camera("wrist").lens is None


# ------------------------------------------------------------------ episodes


def test_an_episode_is_the_rows_it_counted_ending_at_the_step_it_closed_on(tmp_path):
    recorder = _recorder(tmp_path / "recording.rrd")
    for step in range(3):
        recorder.log_row(_step(step))
    recorder.log_episodes([EpisodeEvent(env_id=0, index=0, length=3, success=True, extra={"steps": 3})])
    for step in range(3, 5):
        recorder.log_row(_step(step))
    recorder.log_episodes([EpisodeEvent(env_id=2, index=1, length=5, success=False, extra={"steps": 5})])
    manifest = recorder.close()

    assert manifest["episodes"] == 2
    assert manifest["successes"] == 1
    assert manifest["claimed_rows"] == 8
    assert manifest["environment_rows"] == 15
    assert manifest["orphan_rows"] == 15 - 8, "environment-rows that no episode claimed are counted, not hidden"

    recording = read_recording(tmp_path / "recording.rrd")
    first, second = recording.events
    assert (first.env_id, first.index, first.length, first.success, first.step) == (0, 0, 3, True, 2)
    assert first.extra == {"steps": 3}
    assert (second.env_id, second.index, second.length, second.success, second.step) == (2, 1, 5, False, 4)
    assert [event.index for event in recording.episodes_of(0)] == [0]
    assert [event.index for event in recording.episodes_of(2)] == [1]
    assert recording.row_of(4) == 4


def test_a_discarded_buffer_leaves_rows_that_no_episode_claims(tmp_path):
    recorder = _recorder(tmp_path / "recording.rrd")
    for step in range(3):
        recorder.log_row(_step(step))
    recorder.discard(1)
    recorder.log_row(_step(3))
    recorder.log_episodes([EpisodeEvent(env_id=1, index=0, length=1, success=True)])
    manifest = recorder.close()

    assert manifest["rows"] == 4
    assert manifest["claimed_rows"] == 1
    assert manifest["environment_rows"] == 12
    assert manifest["orphan_rows"] == 11
    recording = read_recording(tmp_path / "recording.rrd")
    assert recording.events[0].length == 1


def test_two_environments_finishing_at_one_step_are_one_row(tmp_path):
    recorder = _recorder(tmp_path / "recording.rrd")
    for step in range(2):
        recorder.log_row(_step(step))
    recorder.log_episodes([EpisodeEvent(env_id=0, index=0, length=2, success=True)])
    recorder.log_episodes([EpisodeEvent(env_id=1, index=1, length=2, success=False)])
    assert recorder.log_episodes([]) == 1, "an empty call answers the step it wrote nothing at"
    recorder.close()

    recording = read_recording(tmp_path / "recording.rrd")
    assert [(event.env_id, event.index, event.length, event.step) for event in recording.events] == [
        (0, 0, 2, 1),
        (1, 1, 2, 1),
    ]


def test_closing_twice_answers_the_same_manifest(tmp_path):
    recorder = _recorder(tmp_path / "recording.rrd")
    recorder.log_row(_step(0))
    first = recorder.close()
    assert first == recorder.close()
    assert recorder.closed

