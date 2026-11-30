"""What the recording layer refuses: a row, a frame, an episode or a file that cannot be honoured.

Every case here is a refusal rather than a round trip. The recorder's half names the row, setting or file that is
wrong; the reader's half covers a recording that is missing its schema, short of a step, or disagreeing with the
schema it carries.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("rerun")

from export.episode import ObservationBlock  # noqa: E402
from recording.reader import read_recording  # noqa: E402
from recording.schema import (  # noqa: E402
    ENCODING_JPEG,
    ENCODING_RAW,
    STATE_JOINT,
    SCHEMA_VERSION,
    STATE_POSE,
    EpisodeEvent,
    RecordingError,
)
from _recording_scene import ENVS, HEIGHT, WIDTH, _frame, _recorder, _robot, _step  # noqa: E402


# ------------------------------------------------------------------ what the recorder refuses


def test_writing_after_the_close_is_refused(tmp_path):
    recorder = _recorder(tmp_path / "recording.rrd")
    recorder.log_row(_step(0))
    recorder.close()
    with pytest.raises(RecordingError, match="is closed"):
        recorder.log_row(_step(1))
    with pytest.raises(RecordingError, match="is closed"):
        recorder.log_cameras({})


def test_a_row_with_the_wrong_number_of_environments_is_refused(tmp_path):
    recorder = _recorder(tmp_path / "recording.rrd")
    with pytest.raises(RecordingError, match=f"holds {ENVS} environment"):
        recorder.log_row(_step(0, envs=2))
    assert recorder.index == 0, "a refused row is not a row"


def test_a_row_whose_observation_blocks_are_another_task_s_are_refused(tmp_path):
    blocks = (ObservationBlock(name="policy.cup", channels=("x",)),)
    recorder = _recorder(tmp_path / "recording.rrd", observation_blocks=blocks)
    other = (ObservationBlock(name="policy.goal", channels=("goal",)),)
    with pytest.raises(RecordingError, match="observation blocks are"):
        recorder.log_row(_step(0, observation=np.zeros((ENVS, 1), dtype=np.float32), blocks=other))


def test_a_step_that_carries_no_observation_is_refused(tmp_path):
    blocks = (ObservationBlock(name="policy.cup", channels=("x",)),)
    recorder = _recorder(tmp_path / "recording.rrd", observation_blocks=blocks)
    # `BatchStep` refuses this pairing itself, so the recorder's own guard is reached with a step that skipped it: a
    # recording layer that trusts its caller to have built one container is a recording layer with a hole in it.
    step = _step(0, observation=np.zeros((ENVS, 1), dtype=np.float32), blocks=blocks)
    stub = SimpleNamespace(
        **{
            **{name: getattr(step, name) for name in ("env_ids", "joint_position", "gripper_position")},
            "action_joint": step.action_joint,
            "action_gripper": step.action_gripper,
            "observation": None,
            "observation_blocks": blocks,
        }
    )
    with pytest.raises(RecordingError, match="carries no observation"):
        recorder.log_row(stub)


def test_tool_poses_asked_for_and_not_supplied_are_refused(tmp_path):
    recorder = _recorder(tmp_path / "recording.rrd", record_ee=True)
    with pytest.raises(RecordingError, match="records 'ee_state'"):
        recorder.log_row(_step(0, ee=False))


def test_frames_before_any_row_are_refused(tmp_path):
    recorder = _recorder(tmp_path / "recording.rrd", cameras={"wrist": ("rgb",)})
    with pytest.raises(RecordingError, match="no row has been logged"):
        recorder.log_cameras({"wrist": _frame(0)})


def test_a_missing_view_frame_is_refused_by_name(tmp_path):
    recorder = _recorder(tmp_path / "recording.rrd", cameras={"wrist": ("rgb",), "scene": ("rgb",)})
    recorder.log_row(_step(0))
    with pytest.raises(RecordingError, match="view 'scene' was not read"):
        recorder.log_cameras({"wrist": _frame(0)})


def test_a_frame_of_the_wrong_shape_or_dtype_is_refused(tmp_path):
    recorder = _recorder(tmp_path / "recording.rrd", cameras={"wrist": ("rgb",)})
    recorder.log_row(_step(0))
    with pytest.raises(RecordingError, match="colour frames of camera view"):
        recorder.log_cameras({"wrist": np.zeros((ENVS, HEIGHT, WIDTH), dtype=np.uint8)})
    with pytest.raises(RecordingError, match="8-bit per channel"):
        recorder.log_cameras({"wrist": np.zeros((ENVS, HEIGHT, WIDTH, 3), dtype=np.float32)})


def test_a_frame_handed_over_as_a_bare_pair_is_accepted(tmp_path):
    recorder = _recorder(tmp_path / "recording.rrd", cameras={"wrist": ("rgb",)})
    recorder.log_row(_step(0))
    assert recorder.log_cameras({"wrist": _frame(0)}) == 0
    assert recorder.frames == 1


def test_depth_declared_and_not_read_is_refused(tmp_path):
    recorder = _recorder(tmp_path / "recording.rrd", cameras={"wrist": ("rgb", "depth")})
    recorder.log_row(_step(0))
    with pytest.raises(RecordingError, match="records depth and this step read none"):
        recorder.log_cameras({"wrist": (_frame(0), None)})


def test_an_episode_longer_than_the_rows_logged_for_it_is_refused(tmp_path):
    recorder = _recorder(tmp_path / "recording.rrd")
    for step in range(2):
        recorder.log_row(_step(step))
    with pytest.raises(RecordingError, match="2 row\\(s\\) have been logged"):
        recorder.log_episodes([EpisodeEvent(env_id=0, index=0, length=3, success=True)])


def test_an_episode_that_closes_twice_with_no_rows_between_is_refused(tmp_path):
    recorder = _recorder(tmp_path / "recording.rrd")
    recorder.log_row(_step(0))
    recorder.log_episodes([EpisodeEvent(env_id=0, index=0, length=1, success=True)])
    with pytest.raises(RecordingError, match="already closed an episode"):
        recorder.log_episodes([EpisodeEvent(env_id=0, index=1, length=0, success=True)])


def test_a_second_episode_of_one_environment_is_accepted_when_rows_were_logged_between(tmp_path):
    """The refusal above is about two closings with no row between them, not about an environment that finished twice.

    A wave of twenty environments and twenty episodes ends whenever the last of them closes, and an environment whose
    episode ended early is reset and stepped again for the rest of the wave - so it closes a *second* episode, with
    hundreds of rows between the two. Reading that as "already closed" makes a recording of any run with an early
    episode impossible, which is what a wave of a policy that ends episodes on a failure term is.
    """
    recorder = _recorder(tmp_path / "recording.rrd")
    recorder.log_row(_step(0))
    recorder.log_episodes([EpisodeEvent(env_id=0, index=0, length=1, success=False)])
    for step in (1, 2):
        recorder.log_row(_step(step))
    recorder.log_episodes([EpisodeEvent(env_id=0, index=1, length=2, success=True)])
    manifest = recorder.close()

    assert manifest["episodes"] == 2
    recording = read_recording(tmp_path / "recording.rrd")
    assert [(event.env_id, event.index, event.length, event.step) for event in recording.events] == [
        (0, 0, 1, 0),
        (0, 1, 2, 2),
    ]


def test_an_episode_of_an_environment_the_run_does_not_have_is_refused(tmp_path):
    recorder = _recorder(tmp_path / "recording.rrd")
    recorder.log_row(_step(0))
    with pytest.raises(RecordingError, match=f"not one of this run's {ENVS}"):
        recorder.log_episodes([EpisodeEvent(env_id=7, index=0, length=1, success=True)])


def test_closing_before_any_row_is_not_an_error_but_an_episode_is(tmp_path):
    recorder = _recorder(tmp_path / "recording.rrd")
    assert recorder.log_episodes([]) == -1, "there is no step yet, and nothing was written"
    with pytest.raises(RecordingError, match="cannot close before any row"):
        recorder.log_episodes([EpisodeEvent(env_id=0, index=0, length=0, success=True)])
    manifest = recorder.close()
    assert manifest["rows"] == 0
    assert manifest["episodes"] == 0


@pytest.mark.parametrize(
    ("setting", "match"),
    [
        ({"env_index": ENVS}, "not one of the run's"),
        ({"env_index": -1}, "not one of the run's"),
        ({"frame_encoding": "webp"}, "not one of"),
        ({"jpeg_quality": 0}, "outside 1..100"),
        ({"jpeg_quality": 101}, "outside 1..100"),
    ],
)
def test_a_recorder_setting_that_cannot_be_honoured_is_refused(tmp_path, setting, match):
    with pytest.raises(ValueError, match=match):
        _recorder(tmp_path / "recording.rrd", **setting)


def test_the_suffix_is_added_when_it_is_missing(tmp_path):
    recorder = _recorder(tmp_path / "run")
    recorder.log_row(_step(0))
    recorder.close()
    assert (tmp_path / "run.rrd").exists()


def test_the_manifest_counts_the_file_and_the_run(tmp_path):
    recorder = _recorder(
        tmp_path / "recording.rrd", cameras={"wrist": ("rgb",)}, frame_encoding=ENCODING_RAW, record_ee=True
    )
    for step in range(2):
        recorder.log_row(_step(step, ee=True))
        recorder.log_cameras({"wrist": _frame(step)})
    recorder.log_episodes([EpisodeEvent(env_id=0, index=0, length=2, success=True)])
    manifest = recorder.close()

    assert manifest["file"] == "recording.rrd"
    assert manifest["bytes"] == (tmp_path / "recording.rrd").stat().st_size
    assert manifest["rows"] == 2
    assert manifest["frames"] == 2
    assert manifest["episodes"] == 1
    assert manifest["successes"] == 1
    assert manifest["claimed_rows"] == 2
    assert manifest["environment_rows"] == 6
    assert manifest["orphan_rows"] == 4
    assert manifest["fps"] == 30.0
    assert manifest["envs"] == ENVS
    assert manifest["env_index"] == 0
    assert manifest["frame_encoding"] == ENCODING_RAW
    assert manifest["schema_version"] == SCHEMA_VERSION
    assert manifest["rerun"]
    assert STATE_POSE in manifest["channels"]


def test_the_missing_sdk_is_named(monkeypatch):
    import sys

    from recording.schema import RecordingError as Error
    from recording.sdk import import_rerun

    monkeypatch.setitem(sys.modules, "rerun", None)
    with pytest.raises(Error, match="rerun-sdk"):
        import_rerun()


# ------------------------------------------------------------------ what the reader refuses


def test_a_recording_that_is_not_there_is_refused(tmp_path):
    with pytest.raises(RecordingError, match="no recording at"):
        read_recording(tmp_path / "nothing.rrd")


def _raw_stream(path, *, schema: dict, chunks: dict[str, list[int]]):
    """Writes a recording by hand, so a reader can be handed a file no recorder would have produced."""
    import rerun as rr

    stream = rr.RecordingStream("handmade", recording_id="handmade")
    stream.save(str(path))
    stream.log("run/schema", rr.TextDocument(json.dumps(schema)), static=True)
    for entity, steps in chunks.items():
        for step in steps:
            stream.set_time("step", sequence=int(step))
            stream.log(entity, rr.Scalars([float(step)] * 3))
    stream.flush()
    stream.disconnect()
    return path


def _handmade_schema() -> dict:
    return {
        "version": 1,
        "fps": 30.0,
        "num_envs": 1,
        "task": "",
        "robot": _robot().to_dict(),
        "channels": [
            {"path": STATE_JOINT, "name": "joint_position", "role": "state", "width": 3, "names": [], "layout": "flat"}
        ],
        "cameras": [],
    }


def test_a_recording_with_no_schema_document_is_refused(tmp_path):
    import rerun as rr

    path = tmp_path / "bare.rrd"
    stream = rr.RecordingStream("bare", recording_id="bare")
    stream.save(str(path))
    for step in range(2):
        stream.set_time("step", sequence=step)
        stream.log(STATE_JOINT, rr.Scalars([1.0, 2.0, 3.0]))
    stream.flush()
    stream.disconnect()
    with pytest.raises(RecordingError, match="no schema document"):
        read_recording(path)


def test_a_channel_that_missed_a_step_is_refused(tmp_path):
    path = _raw_stream(
        tmp_path / "short.rrd",
        schema=_handmade_schema(),
        chunks={STATE_JOINT: [0, 1], "robot/action/joint_targets": [0, 1, 2]},
    )
    with pytest.raises(RecordingError, match="short of a step"):
        read_recording(path)


def test_a_recording_that_skips_a_step_is_refused(tmp_path):
    path = _raw_stream(tmp_path / "gap.rrd", schema=_handmade_schema(), chunks={STATE_JOINT: [0, 1, 3]})
    with pytest.raises(RecordingError, match="jumps from step 1 to 3"):
        read_recording(path)


def test_two_rows_at_one_step_are_refused(tmp_path):
    path = _raw_stream(tmp_path / "twice.rrd", schema=_handmade_schema(), chunks={STATE_JOINT: [0, 0, 1]})
    with pytest.raises(RecordingError, match="more than one row at step 0"):
        read_recording(path)


def test_a_channel_at_another_width_than_the_schema_says_is_refused(tmp_path):
    import rerun as rr

    path = tmp_path / "wide.rrd"
    stream = rr.RecordingStream("wide", recording_id="wide")
    stream.save(str(path))
    stream.log("run/schema", rr.TextDocument(json.dumps(_handmade_schema())), static=True)
    for step in range(2):
        stream.set_time("step", sequence=step)
        stream.log(STATE_JOINT, rr.Scalars([1.0, 2.0, 3.0, 4.0]))
    stream.flush()
    stream.disconnect()
    with pytest.raises(RecordingError, match="4 value\\(s\\) per row where its schema declares 3"):
        read_recording(path)


def test_a_frame_stored_the_other_way_than_the_schema_declares_is_refused(tmp_path):
    import rerun as rr

    path = tmp_path / "mislabelled.rrd"
    schema = _handmade_schema()
    schema["channels"] = []
    schema["cameras"] = [{"view": "wrist", "data_types": ["rgb"], "encoding": ENCODING_JPEG}]
    stream = rr.RecordingStream("mislabelled", recording_id="mislabelled")
    stream.save(str(path))
    stream.log("run/schema", rr.TextDocument(json.dumps(schema)), static=True)
    frame = _frame(0)
    stream.set_time("step", sequence=0)
    # A raw frame where the schema promises a JPEG: the reader refuses rather than decoding the pixels as a JPEG.
    stream.log("cameras/wrist/image", rr.Image(frame[0]))
    stream.flush()
    stream.disconnect()
    with pytest.raises(RecordingError, match="disagrees with its own schema"):
        read_recording(path)

