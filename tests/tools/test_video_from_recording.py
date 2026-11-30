"""A recording into videos, without a simulator: the whole path is numpy, Pillow and a codec.

This is the test that could not exist before the frames lived in a file. A recording is built here directly out of the
recorder (`recording.RunRecorder`) — 480x270 is not needed, six by eight is — and then read back and encoded, so what is
being checked is the path a person's video actually takes: bytes in the file, pixels out of the reader, frames in the
mp4, and a manifest that says which of them is which.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rerun")
pytest.importorskip("imageio")

from export.episode import ArmSpec, RobotSpec  # noqa: E402
from export.record import BatchStep  # noqa: E402
from recording import ENCODING_RAW, RecordingError, RunRecorder  # noqa: E402
from recording.schema import EpisodeEvent  # noqa: E402
from tools.video_from_recording import (  # noqa: E402
    MANIFEST_FILE,
    main,
    recording_path,
    write_trial_videos,
    write_videos,
)
from visualization.gallery import GALLERY_FILE, GALLERY_INDEX  # noqa: E402

@pytest.fixture
def recording_reads(monkeypatch):
    from tools import video_from_recording as entry
    from tools import video_from_recording_writer as writer

    original, calls = writer.read_recording, []

    def read_once(path):
        calls.append(path)
        return original(path)

    monkeypatch.setattr(entry, "read_recording", read_once)
    monkeypatch.setattr(writer, "read_recording", read_once)
    return calls


HEIGHT, WIDTH = 6, 8
ENVS = 2


def _robot() -> RobotSpec:
    return RobotSpec(
        name="test",
        arms=(ArmSpec(name="arm", joint_names=("j0", "j1"), gripper_joint_names=("f0",), gripper_command_names=("g",)),),
    )


def _step(step: int) -> BatchStep:
    return BatchStep(
        env_ids=np.arange(ENVS, dtype=np.int64),
        joint_position=np.full((ENVS, 2), float(step), dtype=np.float32),
        gripper_position=np.full((ENVS, 1), float(step), dtype=np.float32),
        action_joint=np.full((ENVS, 2), float(step) + 0.5, dtype=np.float32),
        action_gripper=np.full((ENVS, 1), 0.5, dtype=np.float32),
    )


def _frame(step: int, offset: int = 0) -> np.ndarray:
    """One environment's frame: a ramp that moves with the step, so two frames cannot be confused."""
    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    frame[..., 0] = (np.arange(HEIGHT)[:, None] * 9 + step * 3) % 256
    frame[..., 1] = (np.arange(WIDTH)[None, :] * 7 + offset) % 256
    frame[..., 2] = 10 + step * 5
    return frame


def _lens(mode: str = "perspective", fov: float = 90.0) -> dict:
    """Returns a view's lens as a recording writes it: the tier's own lens dictionary at this frame size."""
    from hardware.sensors.lens import LensModel

    return LensModel.from_fov(mode, fov, width=WIDTH, height=HEIGHT).to_dict()


def _recording(root: Path, *, rows: int = 4, views: tuple[str, ...] = ("wrist", "scene"),
               encoding: str = ENCODING_RAW, frame_envs: int = 1, lenses: dict | None = None) -> Path:
    """Writes a small recording of *views* and returns its path."""
    recorder = RunRecorder(
        root / "recording.rrd",
        robot=_robot(),
        fps=30.0,
        num_envs=ENVS,
        task="unit",
        cameras={view: ("rgb",) for view in views},
        lenses=lenses,
        env_index=0,
        frame_envs=frame_envs,
        frame_encoding=encoding,
        identity={"run_id": "unit"},
    )
    for step in range(rows):
        recorder.log_row(_step(step))
        recorder.log_cameras(
            {view: np.stack([_frame(step, offset) for offset in range(ENVS)]) for view in views}
        )
    recorder.close()
    return root / "recording.rrd"


def _event(
    env_id: int,
    index: int,
    length: int,
    *,
    success: bool,
    seed: int | None,
    terminated: bool = False,
    flagged: bool = True,
) -> EpisodeEvent:
    """One episode's closing line, with the fields a trial's name is built from.

    A ``seed`` of ``None`` is what every recording written before a trial *was* a seed carries, and ``flagged=False`` is
    what they carry instead of a termination flag: the closing line names the episode and the outcome and nothing about
    the layout it ran on or how it ended.
    """
    extra: dict = {} if seed is None else {"seed": seed, "trial": index - 1}
    if flagged:
        extra["terminated"] = terminated
    return EpisodeEvent(env_id=env_id, index=index, length=length, success=success, extra=extra)


def _trials_recording(
    root: Path,
    *,
    frame_envs: int = ENVS,
    seeds: tuple[int | None, ...] = (1000, 1001, 1002),
    flagged: bool = True,
) -> Path:
    """Writes a recording of **three trials over two worlds** and returns its path.

    The three outcomes a gallery has to tell apart, one of each: environment 0 solves its first trial (seed 1000,
    success), environment 0's second trial is cut off early (seed 1001, terminated without success), and environment 1's
    one trial uses its whole horizon and misses (seed 1002, failed). The trials are of different lengths, which is what a
    video per trial has to get right: environment 1's episode is seven rows long and environment 0's are two each.
    """
    recorder = RunRecorder(
        root / "recording.rrd",
        robot=_robot(),
        fps=30.0,
        num_envs=ENVS,
        task="unit",
        cameras={view: ("rgb",) for view in ("wrist", "scene")},
        lenses={view: _lens("perspective", 90.0) for view in ("wrist", "scene")},
        env_index=0,
        frame_envs=frame_envs,
        frame_encoding=ENCODING_RAW,
        identity={"run_id": "unit", "mode": "collect"},
    )

    def rows(start: int, stop: int) -> None:
        for step in range(start, stop):
            recorder.log_row(_step(step))
            recorder.log_cameras(
                {view: np.stack([_frame(step, offset) for offset in range(ENVS)]) for view in ("wrist", "scene")}
            )

    rows(0, 2)
    recorder.log_episodes(
        [_event(0, 1, 2, success=True, terminated=False, seed=seeds[0], flagged=flagged)]
    )
    rows(2, 4)
    recorder.log_episodes(
        [_event(0, 2, 2, success=False, terminated=True, seed=seeds[1], flagged=flagged)]
    )
    rows(4, 7)
    recorder.log_episodes(
        [_event(1, 3, 7, success=False, terminated=False, seed=seeds[2], flagged=flagged)]
    )
    recorder.close()
    return root / "recording.rrd"


def test_a_run_directory_resolves_to_the_recording_inside_it(tmp_path: Path) -> None:
    path = _recording(tmp_path)
    assert recording_path(tmp_path) == path

    stray = tmp_path / "elsewhere"
    stray.mkdir()
    with pytest.raises(RecordingError, match="holds no recording.rrd"):
        recording_path(stray)


def test_a_recording_becomes_one_video_per_view_and_a_panel(tmp_path: Path) -> None:
    path = _recording(tmp_path, rows=4)
    manifest = write_videos(path, tmp_path / "video")

    assert manifest["views"] == ["wrist", "scene"]
    assert manifest["frames"] == 4
    assert manifest["fps"] == 30.0
    assert (manifest["width"], manifest["height"]) == (WIDTH, HEIGHT)
    for view in ("wrist", "scene"):
        assert manifest["files"][view]["bytes"] > 0
        assert (tmp_path / "video" / f"{view}.mp4").exists()
    assert manifest["panel"]["bytes"] > 0
    assert (tmp_path / "video" / "panel.mp4").exists()

    written = json.loads((tmp_path / "video" / MANIFEST_FILE).read_text(encoding="utf-8"))
    assert written["recording"] == str(path)
    assert written["rows"] == 4
    assert written["env_index"] == 0
    assert written["frames"] == 4


def test_the_video_holds_the_frames_the_recording_holds(tmp_path: Path) -> None:
    """The claim worth the encode: frame N of the mp4 is frame N of the recording, and not its neighbour."""
    path = _recording(tmp_path, rows=3, views=("wrist",))
    write_videos(path, tmp_path / "video", panel=False)

    import imageio.v2 as imageio

    frames = imageio.mimread(str(tmp_path / "video" / "wrist.mp4"))
    assert len(frames) == 3
    for step in range(3):
        decoded = np.asarray(frames[step])[..., :3]
        # H.264 at this size is lossy, so the check is that the *right* frame came back: the mean is the ramp's, and
        # the frames are far enough apart for that to mean something.
        assert abs(float(decoded.mean()) - float(_frame(step).mean())) <= 4.0
    assert abs(float(frames[0].mean()) - float(frames[1].mean())) > 1.0


def test_one_view_is_written_without_a_panel(tmp_path: Path) -> None:
    path = _recording(tmp_path, rows=2, views=("wrist",))
    manifest = write_videos(path, tmp_path / "video")

    assert manifest["views"] == ["wrist"]
    assert manifest["panel"] is None
    assert manifest["note"] == "one view, so the recording is the video"
    assert not (tmp_path / "video" / "panel.mp4").exists()


def test_named_views_are_written_in_the_order_they_are_named(tmp_path: Path) -> None:
    path = _recording(tmp_path, rows=2)
    manifest = write_videos(path, tmp_path / "video", views=["scene"])
    assert manifest["views"] == ["scene"]
    assert not (tmp_path / "video" / "wrist.mp4").exists()

    with pytest.raises(RecordingError, match="no colour frames for"):
        write_videos(path, tmp_path / "other", views=["wrist", "head"])


def test_a_recording_with_no_frames_cannot_become_a_video(tmp_path: Path) -> None:
    path = _recording(tmp_path, rows=2, views=())
    with pytest.raises(RecordingError, match="no video to write"):
        write_videos(path, tmp_path / "video")


def test_the_tool_writes_where_it_is_told_and_reports_what_it_wrote(tmp_path: Path, capsys, recording_reads) -> None:
    path = _recording(tmp_path, rows=3)
    assert main([str(tmp_path)]) == 0, "a run directory is enough, and the default output is beside the recording"
    assert len(recording_reads) == 1

    assert (tmp_path / "video" / "wrist.mp4").exists()
    assert (tmp_path / "video" / MANIFEST_FILE).exists()
    printed = capsys.readouterr().out
    assert "3 row(s)" in printed and "wrist" in printed and "scene" in printed

    assert main([str(path), "--out", str(tmp_path / "elsewhere"), "--views", "wrist", "--no-panel"]) == 0
    assert len(recording_reads) == 2
    assert (tmp_path / "elsewhere" / "wrist.mp4").exists()
    assert not (tmp_path / "elsewhere" / "panel.mp4").exists()


def test_a_video_of_the_world_that_was_chosen(tmp_path: Path) -> None:
    """A recording can hold every world's frames — what a dataset needs — and a video is still of one world."""
    path = _recording(tmp_path, rows=2, views=("wrist",), frame_envs=ENVS)
    manifest = write_videos(path, tmp_path / "video", env=1, panel=False)
    assert manifest["frames"] == 2

    import imageio.v2 as imageio

    frames = imageio.mimread(str(tmp_path / "video" / "wrist.mp4"))
    written = json.loads((tmp_path / "video" / MANIFEST_FILE).read_text(encoding="utf-8"))
    assert written["env"] == 1 and written["envs"] == ENVS
    for step in range(2):
        # Environment 1's frame is the one with the green channel offset by 1 — which is what `_frame` writes.
        assert abs(float(np.asarray(frames[step])[..., 1].mean()) - float(_frame(step, 1)[..., 1].mean())) <= 4.0

    with pytest.raises(RecordingError, match=f"no environment {ENVS} to write a video of"):
        write_videos(path, tmp_path / "other", env=ENVS, panel=False)


def test_the_tool_takes_a_world_on_the_command_line(tmp_path: Path) -> None:
    _recording(tmp_path, rows=2, views=("wrist",), frame_envs=ENVS)
    assert main([str(tmp_path), "--env", "1", "--no-panel"]) == 0
    written = json.loads((tmp_path / "video" / MANIFEST_FILE).read_text(encoding="utf-8"))
    assert written["env"] == 1


def test_a_recording_that_is_not_there_is_a_usage_error(tmp_path: Path, capsys) -> None:
    assert main([str(tmp_path / "nothing.rrd")]) == 3
    assert "no recording at" in capsys.readouterr().err


def test_a_jpeg_recording_becomes_the_same_video(tmp_path: Path) -> None:
    """The encoding is the writer's setting, so both kinds of file go through this tool unchanged."""
    path = _recording(tmp_path, rows=3, views=("wrist",), encoding="jpeg")
    manifest = write_videos(path, tmp_path / "video", panel=False)
    assert manifest["frames"] == 3
    assert manifest["files"]["wrist"]["bytes"] > 0


def test_a_recording_can_be_viewed_through_another_lens(tmp_path: Path) -> None:
    """The reason a recording states its lens: a fisheye of frames that were drawn as a pinhole, with no renderer.

    The geometry is `tests/visualization/test_reproject.py`'s business — this is the plumbing that has to be right for
    it to be reachable from a command line: the *source* lens comes from the file and not from a flag, the target is
    built by the shared flag vocabulary, and both are written into the manifest so a video can say what it is a view
    through. The frames are re-projected rather than re-rendered, which is the only way to get a fisheye here at all.
    """
    source = _lens("perspective", 90.0)
    path = _recording(tmp_path, rows=3, views=("wrist",), lenses={"wrist": source})
    manifest = write_videos(
        path,
        tmp_path / "video",
        panel=False,
        lens_options={"projection": "fisheye_equidistant", "fov": 170.0, "width": None, "height": None},
    )
    assert manifest["frames"] == 3
    assert manifest["files"]["wrist"]["bytes"] > 0

    written = json.loads((tmp_path / "video" / MANIFEST_FILE).read_text(encoding="utf-8"))
    assert written["source_lenses"] == {"wrist": source}, "the recorded lens was not carried into the manifest"
    from hardware.sensors.lens import LensModel

    target = LensModel.from_dict(written["viewed_through"]["wrist"])
    assert target.mode == "fisheye_equidistant"
    assert target.horizontal_fov_deg == pytest.approx(170.0, abs=1e-6)
    assert (target.width, target.height) == (WIDTH, HEIGHT), "a re-projection defaults to the recorded resolution"
    # Nothing was written for the view the flags did not cover, so a manifest cannot claim a view it did not re-project.
    assert list(written["viewed_through"]) == ["wrist"]

    import imageio.v2 as imageio

    assert len(imageio.mimread(str(tmp_path / "video" / "wrist.mp4"))) == 3


def test_a_recording_that_did_not_state_its_lens_cannot_be_reprojected(tmp_path: Path, capsys) -> None:
    """A projection cannot be recovered from a picture, so this is refused by name and not guessed at.

    Every recording written before the field existed is in this state, and so is every run whose lens the tier does not
    know — and the alternative to refusing is a re-projection through a lens nobody declared, which is a picture with no
    way to tell it is wrong.
    """
    path = _recording(tmp_path, rows=2, views=("wrist",))
    with pytest.raises(RecordingError, match="does not say which lens"):
        write_videos(path, tmp_path / "video", panel=False, lens_options={"projection": "fisheye_equidistant"})

    assert main([str(path), "--out", str(tmp_path / "cli"), "--projection", "panoramic"]) == 3
    assert "does not say which lens" in capsys.readouterr().err
    # And with no lens flag at all the same file is written as recorded: the refusal is about the re-projection.
    assert write_videos(path, tmp_path / "plain", panel=False)["frames"] == 2


def test_every_trial_becomes_its_own_video_named_by_seed_and_outcome(tmp_path: Path) -> None:
    """The claim a collection's videos have to satisfy: one file per trial, named by the seed and what happened."""
    path = _trials_recording(tmp_path)
    index = write_trial_videos(path, tmp_path / "video")

    written = sorted(entry.name for entry in (tmp_path / "video").glob("*.mp4"))
    assert written == [
        f"seed-001000-success-{part}.mp4" for part in ("panel", "scene", "wrist")
    ] + [
        f"seed-001001-error-{part}.mp4" for part in ("panel", "scene", "wrist")
    ] + [
        f"seed-001002-failed-{part}.mp4" for part in ("panel", "scene", "wrist")
    ]
    assert index["counts"] == {"success": 1, "failed": 1, "error": 1, "trials": 3}
    assert [entry["outcome"] for entry in index["trials"]] == ["success", "failed", "error"], (
        "the page's order: the successes, then the trials that ran their horizon out, then the errors"
    )
    assert (tmp_path / "video" / GALLERY_FILE).exists() and (tmp_path / "video" / GALLERY_INDEX).exists()
    assert index["source"] == str(path)


def test_a_trial_video_holds_that_trial_s_own_rows(tmp_path: Path) -> None:
    """A video per trial is only worth writing if the window is the episode's: rows 2-3 are not rows 0-1."""
    import imageio.v2 as imageio

    path = _trials_recording(tmp_path)
    write_trial_videos(path, tmp_path / "video", panel=False)

    for name, first, length in (
        ("seed-001000-success-wrist.mp4", 0, 2),
        ("seed-001001-error-wrist.mp4", 2, 2),
        # Environment 1 ran one trial across the whole recording: seven rows, from the first.
        ("seed-001002-failed-wrist.mp4", 0, 7),
    ):
        frames = imageio.mimread(str(tmp_path / "video" / name))
        assert len(frames) == length, f"{name} holds {len(frames)} frame(s)"
        decoded = np.asarray(frames[0])[..., :3]
        assert abs(float(decoded.mean()) - float(_frame(first).mean())) <= 4.0, (
            f"{name} starts at the wrong row: it should be row {first}"
        )


def test_a_trial_of_a_world_the_recording_did_not_keep_is_reported_and_not_invented(tmp_path: Path) -> None:
    """A recording keeps one world's frames unless it was asked for all of them, and the page has to say so."""
    path = _trials_recording(tmp_path, frame_envs=1)
    index = write_trial_videos(path, tmp_path / "video")

    assert index["counts"]["trials"] == 2, "environment 1's trial is not in the gallery, because it has no picture"
    assert "did not keep frames for" in index["note"]
    assert not (tmp_path / "video" / "seed-001002-failed-wrist.mp4").exists()


def test_a_trial_with_no_seed_is_named_by_episode_and_the_page_says_so(tmp_path: Path) -> None:
    """Every recording written before a trial was a seed is in this state, and the name must not invent a seed."""
    path = _trials_recording(tmp_path, seeds=(None, None, None))
    index = write_trial_videos(path, tmp_path / "video", panel=False)

    assert (tmp_path / "video" / "episode-000001-success-wrist.mp4").exists()
    assert (tmp_path / "video" / "seed-001000-success-wrist.mp4").exists() is False
    assert "carry no seed" in index["note"] and "carry no termination flag" not in index["note"], (
        "these episodes do carry `terminated`, so the outcomes are told apart"
    )
    assert [entry["seed"] for entry in index["trials"]] == [None, None, None]


def test_a_recording_that_cannot_tell_its_failures_apart_says_so(tmp_path: Path) -> None:
    """Before a closing line carried `terminated`, only success was decidable, and the page must not imply more."""
    path = _trials_recording(tmp_path, seeds=(None, None, None), flagged=False)
    index = write_trial_videos(path, tmp_path / "video", panel=False)

    assert "carry no termination flag" in index["note"]
    assert index["counts"] == {"success": 1, "failed": 2, "error": 0, "trials": 3}, (
        "the episode that ended early is counted as failed, because the file does not say it ended early"
    )


def test_the_trials_can_be_viewed_through_another_lens_too(tmp_path: Path) -> None:
    """The lens flags are the whole-run path's, and a trial's frames go through the same re-projection."""
    import imageio.v2 as imageio

    path = _trials_recording(tmp_path)
    write_trial_videos(
        path,
        tmp_path / "video",
        views=["wrist"],
        panel=False,
        lens_options={"projection": "fisheye_equidistant", "fov": 170.0, "width": None, "height": None},
    )
    assert len(imageio.mimread(str(tmp_path / "video" / "seed-001000-success-wrist.mp4"))) == 2


def test_a_recording_with_no_closed_episode_has_no_trials_to_write(tmp_path: Path) -> None:
    """A run cut off mid-episode has rows and no episodes: a trial is an episode, so there is nothing to name."""
    path = _recording(tmp_path, rows=3)
    with pytest.raises(RecordingError, match="holds no closed episode"):
        write_trial_videos(path, tmp_path / "video")


def test_the_command_line_writes_the_trials_and_refuses_a_world_beside_them(tmp_path: Path, capsys, recording_reads) -> None:
    """`--per-episode` and `--env` are different questions, and one command cannot answer both."""
    _trials_recording(tmp_path)
    assert main([str(tmp_path), "--per-episode", "--no-panel"]) == 0
    assert len(recording_reads) == 1

    assert (tmp_path / "video" / "seed-001002-failed-wrist.mp4").exists()
    assert (tmp_path / "video" / GALLERY_FILE).exists()
    printed = capsys.readouterr().out
    assert "3 trial(s)" in printed and "1 success, 1 failed, 1 error" in printed

    assert main([str(tmp_path), "--per-episode", "--env", "1", "--out", str(tmp_path / "elsewhere")]) == 3
    assert "different questions" in capsys.readouterr().err


def test_the_tool_reports_the_lens_it_viewed_through(tmp_path: Path, capsys) -> None:
    """A person watching the video has to be able to tell it from the recording's own, in the log and in the manifest."""
    _recording(tmp_path, rows=2, views=("wrist",), lenses={"wrist": _lens("perspective", 90.0)})
    assert main([str(tmp_path), "--no-panel", "--projection", "fisheye_equidistant", "--fov", "150"]) == 0
    printed = capsys.readouterr().out
    assert "viewed through" in printed and "fisheye_equidistant" in printed and "150.00" in printed

    assert main([str(tmp_path), "--out", str(tmp_path / "bad"), "--no-panel", "--fov", "400"]) == 3
    assert "field of view" in capsys.readouterr().err
