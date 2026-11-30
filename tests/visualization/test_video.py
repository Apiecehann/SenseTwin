"""The camera video's own logic: what it writes, and what it refuses.

The frames themselves are real only in `tests/integration/test_camera_render.py`, which pays for a Newton scene once.
This pins the parts that decide *what those frames mean to a video* — which environment it keeps, the order the views
land in, and the refusals — against stand-in sensors that return arrays, so a video can be checked on a CPU with no
renderer and no codec in the way. Reading a sensor is the sensor's own contract and is tested with it
(`tests/hardware/test_camera_tier_readers.py`).

The refusals are tested as hard as the writes because every one of them is a silent failure otherwise: a missing view
recorded as the previous frame, an off-the-end environment recorded as environment 0, or a panel that lays its views out
in the wrong order all produce a video of the right shape that shows something else. The panel's *layout* is tested here
too, at the sizes a run really records — a camera's 480x270 beside a pad's 64x64.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from visualization.video import (
    PANEL_FILE,
    RECORDED_DATA_TYPES,
    CameraRecorder,
)

WRITERS: dict[str, "_FakeWriter"] = {}


class _Tensor:
    """A stand-in for a torch tensor: only what the frame reader uses."""

    def __init__(self, array: np.ndarray) -> None:
        self.array = array

    @property
    def shape(self) -> tuple[int, ...]:
        return self.array.shape

    def permute(self, *axes: int) -> "_Tensor":
        return _Tensor(np.transpose(self.array, axes))

    def __getitem__(self, item: object) -> "_Tensor":
        return _Tensor(self.array[item])

    def dim(self) -> int:
        return int(self.array.ndim)

    def to(self, _device: str) -> "_Tensor":
        return self

    def numpy(self) -> np.ndarray:
        return self.array

    def astype(self, dtype: object) -> np.ndarray:
        return self.array.astype(dtype)


class _Buffer:
    """A stand-in for the tensor a camera buffer holds."""

    def __init__(self, array: np.ndarray) -> None:
        self.torch = _Tensor(array)


class _Sensor:
    """A stand-in for a camera sensor: the newest frame, with or without depth."""

    def __init__(self, rgb: np.ndarray, depth: np.ndarray | None = None) -> None:
        output = {"rgb": _Buffer(rgb)}
        if depth is not None:
            output["depth"] = _Buffer(depth)
        self.data = type("Data", (), {"output": output})()


class _FakeWriter:
    """A stand-in for an mp4 writer: it remembers the frames it was given."""

    def __init__(self) -> None:
        self.frames: list[np.ndarray] = []
        self.closed = False

    def append_data(self, frame: np.ndarray) -> None:
        assert not self.closed, "a frame was appended to a closed writer"
        self.frames.append(np.array(frame))

    def close(self) -> None:
        self.closed = True


def _fake_factory(path: Path, _fps: float) -> _FakeWriter:
    """Opens a stand-in writer and remembers it by file name, so the test can read it back."""
    writer = _FakeWriter()
    WRITERS[path.name] = writer
    return writer


@pytest.fixture(autouse=True)
def _clean_writers():
    """Empties the writer registry around every test, so one test cannot read another's frames."""
    WRITERS.clear()
    yield
    WRITERS.clear()


def _frame(value: int, *, height: int = 4, width: int = 6, environments: int = 1) -> np.ndarray:
    """Returns a frame whose pixels are all ``value``, optionally batched over environments."""
    return np.full((environments, height, width, 3), value, dtype=np.uint8)


def _recorder(path: Path, views=("wrist", "scene"), **kwargs) -> CameraRecorder:
    """Returns a recorder writing through the stand-in factory."""
    kwargs.setdefault("writer_factory", _fake_factory)
    return CameraRecorder(path, views, **kwargs)


# ---------------------------------------------------------------------------- what is recorded


def test_every_view_is_written_to_its_own_video_and_to_the_panel() -> None:
    """One file per view plus one side-by-side, and the panel's order is the views' own panel order."""
    recorder = _recorder(Path("nowhere"), views=("wrist", "scene"))
    recorder.capture({"wrist": _Sensor(_frame(10)), "scene": _Sensor(_frame(20))})
    recorder.capture({"wrist": _Sensor(_frame(11)), "scene": _Sensor(_frame(21))})
    manifest = recorder.close()

    assert [int(frame[0, 0, 0]) for frame in WRITERS["wrist.mp4"].frames] == [10, 11]
    assert [int(frame[0, 0, 0]) for frame in WRITERS["scene.mp4"].frames] == [20, 21]
    # Left panel is the first named view, so the seam is at the wrist frame's width.
    panel = WRITERS[PANEL_FILE].frames
    assert len(panel) == 2 and panel[0].shape == (4, 12, 3)
    assert int(panel[0][0, 0, 0]) == 10 and int(panel[0][0, 6, 0]) == 20
    assert manifest["panel"]["views"] == ["wrist", "scene"]


def test_the_environment_that_is_not_the_first_is_the_one_recorded() -> None:
    """A camera is one tiled sensor over every world, so the index is what chooses the tile, not the render."""
    recorder = _recorder(Path("nowhere"), views=("wrist",), env_index=1)
    batched = np.stack([_frame(1)[0], _frame(2)[0], _frame(3)[0]])
    captured = recorder.capture({"wrist": _Sensor(batched)})
    assert int(captured["wrist"][0, 0, 0]) == 2
    assert int(WRITERS["wrist.mp4"].frames[0][0, 0, 0]) == 2


def test_the_manifest_says_what_was_written() -> None:
    """The manifest is the only record of what a video is: its size, rate, length and which world it shows."""
    recorder = _recorder(Path("nowhere"), views=("wrist", "scene"), fps=30.0, env_index=0)
    for _ in range(3):
        recorder.capture({"wrist": _Sensor(_frame(1)), "scene": _Sensor(_frame(2))})
    manifest = recorder.close()

    assert manifest["views"] == ["wrist", "scene"]
    assert manifest["data_types"] == list(RECORDED_DATA_TYPES) == ["rgb"]
    assert (manifest["width"], manifest["height"]) == (6, 4)
    assert manifest["frames"] == 3
    assert manifest["fps"] == 30.0
    assert manifest["seconds"] == pytest.approx(0.1)
    assert manifest["env_index"] == 0
    assert manifest["note"] is None
    assert set(manifest["files"]) == {"wrist", "scene"}
    assert manifest["files"]["wrist"]["file"] == "wrist.mp4"
    assert manifest["panel"]["file"] == PANEL_FILE
    assert recorder.closed and recorder.frames == 3


def test_a_recording_that_captured_nothing_writes_nothing() -> None:
    """A run refused before it stepped leaves no empty files: a writer is opened by the first frame, not by the plan."""
    recorder = _recorder(Path("nowhere"), views=("wrist",))
    manifest = recorder.close()

    assert manifest["frames"] == 0 and manifest["files"] == {} and manifest["panel"] is None
    assert manifest["width"] is None and manifest["height"] is None and manifest["seconds"] == 0.0
    assert WRITERS == {}


def test_closing_twice_returns_the_manifest_the_first_close_built() -> None:
    """The normal path and an exception path both close, so closing has to be idempotent."""
    recorder = _recorder(Path("nowhere"), views=("wrist",))
    recorder.capture({"wrist": _Sensor(_frame(1))})
    first = recorder.close()
    assert recorder.close() is first


# ---------------------------------------------------------------------------- what is refused


def test_a_recording_needs_a_view() -> None:
    """A recording of no views is a file that cannot exist, so it is refused when it is built."""
    with pytest.raises(ValueError, match="at least one camera view"):
        CameraRecorder(Path("nowhere"), ())


def test_a_view_is_recorded_once() -> None:
    """The same view twice would be two panels of one camera; the tier refuses it and so does this."""
    with pytest.raises(ValueError, match="twice"):
        CameraRecorder(Path("nowhere"), ("wrist", "wrist"))


def test_a_negative_environment_index_is_refused() -> None:
    """``-1`` is a plausible way to write "the last one" and would silently record the first here."""
    with pytest.raises(ValueError, match="environment index"):
        CameraRecorder(Path("nowhere"), ("wrist",), env_index=-1)


def test_a_view_with_no_sensor_is_refused_before_anything_is_written() -> None:
    """Every view is read before anything is written, so a mapping that cannot be recorded cannot desynchronise one."""
    recorder = _recorder(Path("nowhere"), views=("wrist", "scene"))
    with pytest.raises(ValueError, match="no sensor"):
        recorder.capture({"wrist": _Sensor(_frame(1))})

    assert recorder.frames == 0 and WRITERS == {}, "the views that could be read must not be a frame ahead"


def test_a_frame_with_fewer_environments_than_the_index_is_refused() -> None:
    """Recording environment 4 of a one-environment run would otherwise be an index error or the wrong world."""
    recorder = _recorder(Path("nowhere"), views=("wrist",), env_index=4)
    with pytest.raises(ValueError, match="environment"):
        recorder.capture({"wrist": _Sensor(_frame(1))})


def test_capturing_after_close_is_refused() -> None:
    """A frame appended after the writers closed is not in the video, so it is an error rather than a no-op."""
    recorder = _recorder(Path("nowhere"), views=("wrist",))
    recorder.capture({"wrist": _Sensor(_frame(1))})
    recorder.close()
    with pytest.raises(RuntimeError, match="closed"):
        recorder.capture({"wrist": _Sensor(_frame(2))})


# ---------------------------------------------------------------------------- the panel's layout and its one absence


def test_one_view_has_no_panel_and_says_so() -> None:
    """With one view the recording *is* the video; a second copy of it would be a file that says nothing new."""
    recorder = _recorder(Path("nowhere"), views=("wrist",))
    recorder.capture({"wrist": _Sensor(_frame(1))})
    manifest = recorder.close()

    assert manifest["panel"] is None
    assert "one view" in manifest["note"]
    assert PANEL_FILE not in WRITERS


def test_a_camera_and_a_pad_are_one_panel_at_the_camera_s_height() -> None:
    """The two frame sizes a run really records: the pad is drawn at a whole factor and centred, not stretched.

    A pad's frame is its own renderer's cast on the pad's own 64x64 grid and a camera's is its mount's resolution, which
    is what makes the panel a layout rather than a concatenation (`docs/04-hardware` §14.6). The factor is whole — 4
    panel pixels per pad pixel, so a pad pixel stays a 4x4 block — and the letterbox band is the background colour, so
    the picture says which view was the smaller one.
    """
    from visualization.software import BACKGROUND

    recorder = _recorder(Path("nowhere"), views=("wrist", "pad_left"))
    recorder.capture(
        {
            "wrist": _Sensor(_frame(10, height=270, width=480)),
            "pad_left": _Sensor(_frame(20, height=64, width=64)),
        }
    )
    manifest = recorder.close()

    panel = WRITERS[PANEL_FILE].frames[0]
    assert panel.shape == (270, 480 + 256, 3), "the pad was not drawn at 4 panel pixels per frame pixel"
    assert int(panel[0, 0, 0]) == 10 and int(panel[269, 479, 0]) == 10, "the camera frame was not drawn as it came"
    assert tuple(int(v) for v in panel[0, 480]) == BACKGROUND, "the pad's letterbox band is not the background"
    assert int(panel[7, 480, 0]) == 20 and int(panel[262, 735, 0]) == 20, "the pad's own pixels are not where they go"

    assert (manifest["panel"]["width"], manifest["panel"]["height"]) == (736, 270)
    assert manifest["panel"]["view_sizes"] == {"wrist": [480, 270], "pad_left": [64, 64]}
    assert manifest["note"] is None


def test_the_panel_can_be_turned_off() -> None:
    """A caller that wants only the per-view files is not made to encode a third video."""
    recorder = _recorder(Path("nowhere"), views=("wrist", "scene"), panel=False)
    recorder.capture({"wrist": _Sensor(_frame(1)), "scene": _Sensor(_frame(2))})
    manifest = recorder.close()

    assert manifest["panel"] is None and manifest["note"] is None
    assert set(WRITERS) == {"wrist.mp4", "scene.mp4"}


# ---------------------------------------------------------------------------- the real codec


def test_the_default_writer_writes_a_video_a_reader_can_open(tmp_path: Path) -> None:
    """The stand-in writers above show what is *fed* to the writer; this shows the writer accepts it.

    It is the one test here that needs a codec (imageio's ffmpeg plugin), which is why it is the one that skips rather
    than the file being marked slow: the recording logic above is the part that can be wrong in a way a video cannot
    show.
    """
    imageio = pytest.importorskip("imageio.v2")

    recorder = CameraRecorder(tmp_path / "video", ("wrist", "scene"), fps=30.0, panel=True)
    for step in range(3):
        recorder.capture(
            {
                "wrist": _Sensor(_frame(step * 20, height=8, width=12)),
                "scene": _Sensor(_frame(step * 20 + 5, height=8, width=12)),
            }
        )
    manifest = recorder.close()

    for view in ("wrist", "scene"):
        path = tmp_path / "video" / f"{view}.mp4"
        assert path.exists() and manifest["files"][view]["bytes"] > 0
        frames = imageio.mimread(path)
        assert len(frames) == 3, f"{view}.mp4 holds {len(frames)} frames"
        assert frames[0].shape[:2] == (8, 12), "the writer resampled the frame"
    panel = tmp_path / "video" / PANEL_FILE
    assert panel.exists() and manifest["panel"]["bytes"] > 0
    assert imageio.mimread(panel)[0].shape[:2] == (8, 24)
