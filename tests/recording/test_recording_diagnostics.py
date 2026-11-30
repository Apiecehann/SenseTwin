"""An analysis' own channels, and the recording accessors that serve every channel back.

A diagnostic rides at the same steps as the states so it lines up with them, and the cases here are both halves:
what a recorder accepts as a diagnostic channel, and what a reader answers for one — beside the channel-spec
rules that keep a scope from claiming an axis it does not have.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("rerun")

from recording.reader import read_recording  # noqa: E402
from recording.schema import (  # noqa: E402
    ENCODING_RAW,
    ROLE_DIAGNOSTIC,
    ROLE_STATE,
    SCOPE_ENVIRONMENT,
    SCOPE_RECORDED,
    STATE_JOINT,
    ChannelSpec,
    EpisodeEvent,
    RecordingError,
)
from _recording_scene import ENVS, _depth, _frame, _recorder, _step  # noqa: E402


# ------------------------------------------------------------------ diagnostics


def test_a_diagnostic_of_every_environment_comes_back_one_row_per_step(tmp_path):
    """An analysis' own channel rides at the same steps as the states, which is what makes it line up with them."""
    force = ChannelSpec(
        path="diagnostics/force/jaw",
        name="force.jaw",
        role=ROLE_DIAGNOSTIC,
        width=2,
        names=("jaw0", "jaw1"),
        scope=SCOPE_ENVIRONMENT,
    )
    recorder = _recorder(tmp_path / "recording.rrd", diagnostics=(force,))
    values = []
    for step in range(4):
        recorder.log_row(_step(step))
        row = np.full((ENVS, 2), step * 1.5, dtype=np.float64)
        values.append(row)
        assert recorder.log_diagnostics({force.path: row}) == step
    recorder.close()

    recording = read_recording(tmp_path / "recording.rrd")
    assert recording.steps.tolist() == [0, 1, 2, 3]
    np.testing.assert_array_equal(recording.channels[force.path], np.stack(values))
    assert recording.diagnostics[force.path].shape == (4, ENVS, 2)
    with pytest.raises(RecordingError, match="carries a value for every environment"):
        recording.diagnostic(force.path), "one row is not one environment's, and the accessor says so"


def test_a_diagnostic_of_the_recorded_environment_comes_back_as_one_value_per_row(tmp_path):
    plan = ChannelSpec(
        path="diagnostics/plan/action",
        name="plan.action",
        role=ROLE_DIAGNOSTIC,
        width=6,
        scope=SCOPE_RECORDED,
    )
    cursor = ChannelSpec(
        path="diagnostics/plan/cursor",
        name="plan.cursor",
        role=ROLE_DIAGNOSTIC,
        width=1,
        scope=SCOPE_RECORDED,
    )
    recorder = _recorder(tmp_path / "recording.rrd", diagnostics=(plan, cursor))
    plans = []
    for step in range(3):
        recorder.log_row(_step(step))
        chunk = np.arange(6, dtype=np.float64) + step
        plans.append(chunk)
        recorder.log_diagnostics({plan.path: chunk, cursor.path: np.asarray([step % 2])})
    recorder.close()

    recording = read_recording(tmp_path / "recording.rrd")
    assert recording.diagnostic(plan.path).shape == (3, 6), "the recorded environment is one 'environment' axis"
    np.testing.assert_array_equal(recording.diagnostic(plan.path), np.stack(plans))
    np.testing.assert_array_equal(recording.diagnostic(cursor.path)[:, 0], [0, 1, 0])


def test_a_recording_with_no_diagnostics_refuses_a_diagnostic_call(tmp_path):
    recorder = _recorder(tmp_path / "recording.rrd")
    recorder.log_row(_step(0))
    with pytest.raises(RecordingError, match="declares no diagnostic channel"):
        recorder.log_diagnostics({"diagnostics/force/jaw": np.zeros((ENVS, 2))})


def test_a_declared_diagnostic_that_is_not_written_is_refused(tmp_path):
    force = ChannelSpec(
        path="diagnostics/force/jaw", name="force.jaw", role=ROLE_DIAGNOSTIC, width=2, scope=SCOPE_ENVIRONMENT
    )
    other = ChannelSpec(
        path="diagnostics/force/hand", name="force.hand", role=ROLE_DIAGNOSTIC, width=1, scope=SCOPE_ENVIRONMENT
    )
    recorder = _recorder(tmp_path / "recording.rrd", diagnostics=(force, other))
    recorder.log_row(_step(0))
    with pytest.raises(RecordingError, match="declared and not written"):
        recorder.log_diagnostics({force.path: np.zeros((ENVS, 2))})
    with pytest.raises(RecordingError, match="written and not declared"):
        recorder.log_diagnostics({force.path: np.zeros((ENVS, 2)), other.path: np.zeros((ENVS, 1)), "nope": 1})


def test_a_diagnostic_of_the_wrong_size_is_refused(tmp_path):
    force = ChannelSpec(
        path="diagnostics/force/jaw", name="force.jaw", role=ROLE_DIAGNOSTIC, width=2, scope=SCOPE_ENVIRONMENT
    )
    recorder = _recorder(tmp_path / "recording.rrd", diagnostics=(force,))
    recorder.log_row(_step(0))
    with pytest.raises(RecordingError, match="holds 4 value"):
        recorder.log_diagnostics({force.path: np.zeros((ENVS, 2), dtype=np.float64)[:, :1].repeat(2, axis=1)[:2]})


def test_a_state_channel_cannot_be_scoped_to_one_environment():
    """A dataset is built from every environment's state, so a per-environment channel has to carry all of them."""
    with pytest.raises(ValueError, match="of the recorded environment only"):
        ChannelSpec(path=STATE_JOINT, name="joint_position", role=ROLE_STATE, width=1, scope=SCOPE_RECORDED)


def test_a_channel_whose_role_is_none_of_the_five_is_refused():
    with pytest.raises(ValueError, match="not a state, action, observation, diagnostic or scene"):
        ChannelSpec(path="a/b", name="b", role="telemetry", width=1)


def test_a_channel_whose_scope_is_neither_is_refused():
    with pytest.raises(ValueError, match="which is neither of"):
        ChannelSpec(path="a/b", name="b", role=ROLE_DIAGNOSTIC, width=1, scope="all")


def test_a_diagnostic_that_is_not_the_recorded_environment_s_is_named(tmp_path):
    force = ChannelSpec(
        path="diagnostics/force/jaw", name="force.jaw", role=ROLE_DIAGNOSTIC, width=2, scope=SCOPE_ENVIRONMENT
    )
    recorder = _recorder(tmp_path / "recording.rrd", diagnostics=(force,))
    recorder.log_row(_step(0))
    recorder.log_diagnostics({force.path: np.zeros((ENVS, 2))})
    recorder.close()

    recording = read_recording(tmp_path / "recording.rrd")
    with pytest.raises(RecordingError, match="not a diagnostic"):
        recording.diagnostic(STATE_JOINT)
    with pytest.raises(RecordingError, match="has no channel at"):
        recording.diagnostic("diagnostics/nope")


def test_every_environment_s_frames_can_be_recorded_one_entity_each(tmp_path):
    """What a dataset needs: an episode of any world has frames, because every world's were written."""
    frames = [_frame(step) for step in range(3)]
    recorder = _recorder(
        tmp_path / "recording.rrd",
        cameras={"wrist": ("rgb",)},
        frame_envs=ENVS,
        frame_encoding=ENCODING_RAW,
    )
    for step, frame in enumerate(frames):
        recorder.log_row(_step(step))
        recorder.log_cameras({"wrist": frame})
    manifest = recorder.close()
    assert manifest["frames"] == 3 * ENVS, "one frame per world per step, not one per step"

    recording = read_recording(tmp_path / "recording.rrd")
    assert recording.frame_envs == ENVS
    assert "cameras/wrist/env_0/image" in recording.entities
    assert "cameras/wrist/env_2/image" in recording.entities
    assert "cameras/wrist/image" not in recording.entities, "the single-world path is not used when all are written"
    for step, frame in enumerate(frames):
        for env in range(ENVS):
            np.testing.assert_array_equal(recording.frame("wrist", step, env), frame[env])
    with pytest.raises(RecordingError, match="no environment 3 in"):
        recording.frame("wrist", 0, ENVS)


def test_one_world_s_frames_are_the_world_that_was_asked_for(tmp_path):
    """``env_index`` chooses the world, and it is the world a recorded-scope diagnostic is of too."""
    frames = [_frame(step) for step in range(2)]
    recorder = _recorder(tmp_path / "recording.rrd", cameras={"wrist": ("rgb",)}, env_index=2,
                         frame_encoding=ENCODING_RAW)
    for step, frame in enumerate(frames):
        recorder.log_row(_step(step))
        recorder.log_cameras({"wrist": frame})
    recorder.close()

    recording = read_recording(tmp_path / "recording.rrd")
    assert recording.frame_envs == 1 and recording.env_index == 2
    assert "cameras/wrist/image" in recording.entities
    for step, frame in enumerate(frames):
        np.testing.assert_array_equal(recording.frame("wrist", step), frame[2])
    # One world's frames are stored alone, at axis 0 whatever that world's index is, so an episode of *another* world
    # must not be handed them: `--video-env 2` is a recording of world 2 and only world 2.
    assert recording.frame_axis(2) == 0
    assert recording.frame_axis(0) is None and recording.frame_axis(1) is None


def test_every_kept_world_is_at_its_own_index_on_the_frame_axis(tmp_path):
    """The other case: several worlds are the *first* ones, so their axis is their index."""
    recorder = _recorder(tmp_path / "recording.rrd", cameras={"wrist": ("rgb",)}, frame_envs=2,
                         frame_encoding=ENCODING_RAW)
    for step in range(2):
        recorder.log_row(_step(step))
        recorder.log_cameras({"wrist": _frame(step)})
    recorder.close()

    recording = read_recording(tmp_path / "recording.rrd")
    assert recording.frame_envs == 2 and recording.env_index == 0
    assert [recording.frame_axis(env) for env in range(ENVS)] == [0, 1] + [None] * (ENVS - 2)
    np.testing.assert_array_equal(recording.frame("wrist", 1, recording.frame_axis(1)), _frame(1)[1])


def test_an_episode_s_rows_are_the_rows_it_counted(tmp_path):
    """One place knows that arithmetic, and it is the recording's own: the closing line names the step and the length."""
    recorder = _recorder(tmp_path / "recording.rrd")
    for step in range(3):
        recorder.log_row(_step(step))
    recorder.log_episodes([EpisodeEvent(env_id=0, index=0, length=3, success=True)])
    for step in range(3, 5):
        recorder.log_row(_step(step))
    recorder.log_episodes([EpisodeEvent(env_id=1, index=1, length=5, success=False)])
    recorder.close()

    recording = read_recording(tmp_path / "recording.rrd")
    first, second = recording.events
    assert recording.episode_rows(first) == slice(0, 3), "it closed at step 2 and is three rows long"
    assert recording.episode_rows(second) == slice(0, 5)

    with pytest.raises(RecordingError, match="reaches before the first row"):
        recording.episode_rows(EpisodeEvent(env_id=0, index=9, length=4, success=True, step=2))


def test_a_recording_cannot_hold_more_worlds_than_the_run_has(tmp_path):
    with pytest.raises(ValueError, match="environment\\(s\\)' frames out of"):
        _recorder(tmp_path / "recording.rrd", cameras={"wrist": ("rgb",)}, frame_envs=ENVS + 1)


def test_depth_is_refused_when_every_world_s_frames_are_recorded(tmp_path):
    """A depth plane is one value per pixel, and every world's would be a second image per world."""
    recorder = _recorder(tmp_path / "recording.rrd", cameras={"wrist": ("rgb", "depth")}, frame_envs=2)
    recorder.log_row(_step(0))
    with pytest.raises(RecordingError, match="multi-environment recording is colour only"):
        recorder.log_cameras({"wrist": (_frame(0), _depth(0))})


def test_a_channel_the_reader_does_not_have_is_named(tmp_path):
    recorder = _recorder(tmp_path / "recording.rrd", cameras={"wrist": ("rgb",)})
    recorder.log_row(_step(0))
    recorder.log_cameras({"wrist": _frame(0)})
    recorder.close()
    recording = read_recording(tmp_path / "recording.rrd")

    with pytest.raises(RecordingError, match="has no channel at"):
        recording.channel("robot/state/nope")
    with pytest.raises(RecordingError, match="no channel for block"):
        recording.block("policy.nope")
    with pytest.raises(RecordingError, match="no colour frames"):
        recording.frame("head", 0)
    with pytest.raises(RecordingError, match="has 1 frame"):
        recording.frame("wrist", 3)
    with pytest.raises(RecordingError, match="no camera view"):
        recording.encoding("head")
    with pytest.raises(RecordingError, match="no row was recorded at step 99"):
        recording.row_of(99)

