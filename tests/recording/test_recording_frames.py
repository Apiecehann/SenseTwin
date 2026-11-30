"""The camera frames: a colour view stored either way, the depth plane beside it, and what a reader gets back.

What a run's video is — JPEG-encoded or raw bytes, one world's frames or every world's, at the shape and dtype
the schema declared, with the two views of one step stored side by side.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("rerun")

from recording.reader import read_recording  # noqa: E402
from recording.schema import ENCODING_JPEG, ENCODING_RAW  # noqa: E402
from _recording_scene import HEIGHT, WIDTH, _depth, _frame, _recorder, _step  # noqa: E402


# ------------------------------------------------------------------ frames


def test_jpeg_frames_come_back_as_pixels(tmp_path):
    frames = [_frame(step) for step in range(3)]
    recorder = _recorder(tmp_path / "recording.rrd", cameras={"wrist": ("rgb",)}, env_index=0)
    for step, frame in enumerate(frames):
        recorder.log_row(_step(step))
        recorder.log_cameras({"wrist": frame})
    manifest = recorder.close()
    assert manifest["frames"] == 3
    assert manifest["frame_encoding"] == ENCODING_JPEG

    recording = read_recording(tmp_path / "recording.rrd")
    assert recording.views == ("wrist",)
    assert recording.encoding("wrist") == ENCODING_JPEG
    assert recording.frame_size("wrist") == (HEIGHT, WIDTH)
    blob = recording.encoded("wrist", 0)
    assert blob[:2] == b"\xff\xd8", "a JPEG starts with its own marker"
    decoded = recording.frame("wrist", 1)
    assert decoded.shape == (HEIGHT, WIDTH, 3)
    assert decoded.dtype == np.uint8
    # Lossy, so this is a tolerance rather than equality: what is checked is that the right frame came back, and that
    # the frames are far enough apart for "the right one" to mean something.
    assert np.abs(decoded.astype(np.int16) - frames[1][0].astype(np.int16)).max() <= 8
    assert abs(float(frames[0][0].mean()) - float(frames[1][0].mean())) > 1.0, "the frames are distinguishable"
    for step, frame in enumerate(frames):
        assert abs(float(recording.frame("wrist", step).mean()) - float(frame[0].mean())) <= 2.0


def test_raw_frames_come_back_bit_identical(tmp_path):
    frames = [_frame(step) for step in range(3)]
    recorder = _recorder(
        tmp_path / "recording.rrd", cameras={"wrist": ("rgb",)}, env_index=0, frame_encoding=ENCODING_RAW
    )
    for step, frame in enumerate(frames):
        recorder.log_row(_step(step))
        recorder.log_cameras({"wrist": frame})
    manifest = recorder.close()
    assert manifest["frame_encoding"] == ENCODING_RAW

    recording = read_recording(tmp_path / "recording.rrd")
    assert recording.encoding("wrist") == ENCODING_RAW
    assert recording.frame_size("wrist") == (HEIGHT, WIDTH)
    for step, frame in enumerate(frames):
        np.testing.assert_array_equal(recording.frame("wrist", step), frame[0])
    assert recording.encoded("wrist", 0).__len__() == HEIGHT * WIDTH * 3


def test_depth_comes_back_in_metres_from_its_own_bytes(tmp_path):
    planes = [_depth(step) for step in range(3)]
    recorder = _recorder(tmp_path / "recording.rrd", cameras={"wrist": ("rgb", "depth")})
    for step, plane in enumerate(planes):
        recorder.log_row(_step(step))
        recorder.log_cameras({"wrist": (_frame(step), plane)})
    recorder.close()

    recording = read_recording(tmp_path / "recording.rrd")
    assert recording.depth["wrist"].shape == (3, HEIGHT, WIDTH)
    assert recording.depth["wrist"].dtype == np.float32
    for step, plane in enumerate(planes):
        np.testing.assert_array_equal(recording.depth["wrist"][step], plane[0])
    assert recording.frame_size("wrist") == (HEIGHT, WIDTH)


def test_only_the_recorded_environment_s_frames_are_written(tmp_path):
    frames = [_frame(step) for step in range(2)]
    recorder = _recorder(
        tmp_path / "recording.rrd", cameras={"wrist": ("rgb",)}, env_index=2, frame_encoding=ENCODING_RAW
    )
    for step, frame in enumerate(frames):
        recorder.log_row(_step(step))
        recorder.log_cameras({"wrist": frame})
    recorder.close()

    recording = read_recording(tmp_path / "recording.rrd")
    for step, frame in enumerate(frames):
        np.testing.assert_array_equal(recording.frame("wrist", step), frame[2])


def test_two_views_are_recorded_side_by_side_in_one_row(tmp_path):
    recorder = _recorder(
        tmp_path / "recording.rrd",
        cameras={"wrist": ("rgb",), "scene": ("rgb", "depth")},
        frame_encoding=ENCODING_RAW,
    )
    recorder.log_row(_step(0))
    recorder.log_cameras({"wrist": _frame(0), "scene": (_frame(1), _depth(2))})
    manifest = recorder.close()

    assert manifest["views"] == ["wrist", "scene"]
    recording = read_recording(tmp_path / "recording.rrd")
    assert recording.views == ("wrist", "scene")
    np.testing.assert_array_equal(recording.frame("wrist", 0), _frame(0)[0])
    np.testing.assert_array_equal(recording.frame("scene", 0), _frame(1)[0])
    np.testing.assert_array_equal(recording.depth["scene"][0], _depth(2)[0])

