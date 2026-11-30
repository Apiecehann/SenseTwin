"""Camera frames in a dataset: how each of the three formats carries them.

A dataset built from a recording can carry its frames, and all three writers hold them now - LeRobot as a video per view
per episode, HDF5 and Zarr as the renderer's own ``(T, H, W, 3)`` uint8 arrays. What is checked here is that the
decision is not a writer dropping something on the floor: a copy either carries the frames or says in its own manifest
that it holds none (`Dataset.without_videos`), and the two integer formats carry them byte for byte.

The recording these tests convert is built out of the recorder with 8x6 frames — no simulator, no asset cache — so the
whole path from a run's file to a dataset's pictures is checkable in milliseconds.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rerun")
pytest.importorskip("imageio")
pytest.importorskip("pyarrow")

from export import ActionRepresentation, ActionSpace, read_dataset, read_manifest, write_dataset  # noqa: E402
from export.episode import ArmSpec, ExportError, Episode, RobotSpec  # noqa: E402
from export.readers.recording import dataset_of, episodes_of  # noqa: E402
from export.record import BatchStep  # noqa: E402
from export.writers.lerobot import LeRobotWriter, read_info, video_file, video_key  # noqa: E402
from recording import ENCODING_RAW, EpisodeEvent, RunRecorder, read_recording  # noqa: E402

ENVS, JOINTS, STEPS = 2, 2, 4
HEIGHT, WIDTH = 6, 8
VIEWS = ("wrist", "scene")


def _robot() -> RobotSpec:
    return RobotSpec(
        name="test",
        arms=(ArmSpec(name="arm", joint_names=("j0", "j1"), gripper_joint_names=("f0",), gripper_command_names=("g",),
                      ee_body="hand"),),
    )


def _step(step: int) -> BatchStep:
    return BatchStep(
        env_ids=np.arange(ENVS, dtype=np.int64),
        joint_position=np.arange(ENVS * JOINTS, dtype=np.float32).reshape(ENVS, JOINTS) + step * 0.25,
        gripper_position=np.full((ENVS, 1), step * 0.5, dtype=np.float32),
        action_joint=np.arange(ENVS * JOINTS, dtype=np.float32).reshape(ENVS, JOINTS) - step * 0.125,
        action_gripper=np.full((ENVS, 1), 1.0, dtype=np.float32),
    )


def _frame(step: int, env: int, view: str) -> np.ndarray:
    """One frame whose every channel says which step, world and view it came from."""
    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    frame[..., 0] = 20 + step * 10
    frame[..., 1] = 30 + env * 40
    frame[..., 2] = 40 + (VIEWS.index(view) * 50)
    return frame


def _cameras(step: int) -> dict[str, np.ndarray]:
    return {
        view: np.stack([_frame(step, env, view) for env in range(ENVS)]) for view in VIEWS
    }


def _recording(root: Path, *, frame_envs: int = ENVS, views: tuple[str, ...] = VIEWS) -> Path:
    """Writes a recording of 2 environments whose episodes end in different worlds.

    The frames are stored **raw**: what these tests check is the path from a recording to a dataset's video, so the
    only lossy hop in it should be the codec at the far end and not the recording's own encoding.
    """
    recorder = RunRecorder(
        root / "recording.rrd",
        robot=_robot(),
        fps=30.0,
        num_envs=ENVS,
        task="unit",
        cameras={view: ("rgb",) for view in views},
        frame_envs=frame_envs,
        frame_encoding=ENCODING_RAW,
        identity={"run_id": "unit", "task_id": "unit-task"},
    )
    for step in range(STEPS):
        recorder.log_row(_step(step))
        recorder.log_cameras(_cameras(step))
        if step == STEPS - 1:
            # Two episodes closing at one step, in the two different environments: each needs its own picture.
            recorder.log_episodes(
                [
                    EpisodeEvent(env_id=0, index=0, length=STEPS, success=True),
                    EpisodeEvent(env_id=1, index=1, length=STEPS, success=False),
                ]
            )
    recorder.close()
    return root / "recording.rrd"


# ------------------------------------------------------------------ the recording into episodes


def test_each_episode_gets_its_own_environment_s_frames(tmp_path: Path) -> None:
    """A dataset's episodes come from every world; the frames have to follow the episode they belong to."""
    path = _recording(tmp_path)
    episodes = episodes_of(read_recording(path), videos=True)

    assert [episode.index for episode in episodes] == [0, 1]
    assert [episode.has_video for episode in episodes] == [True, True]
    for episode in episodes:
        assert sorted(episode.video) == sorted(VIEWS)
        assert episode.video["wrist"].shape == (STEPS, HEIGHT, WIDTH, 3)
        assert episode.video["wrist"].dtype == np.uint8
        for step in range(STEPS):
            np.testing.assert_array_equal(episode.video["wrist"][step], _frame(step, episode.index, "wrist"))
            np.testing.assert_array_equal(episode.video["scene"][step], _frame(step, episode.index, "scene"))


def test_frames_are_refused_when_the_episode_s_world_was_not_recorded(tmp_path: Path) -> None:
    """The refusal names the flag that fixes it, because "no video" and "the world was not recorded" are different."""
    path = _recording(tmp_path, frame_envs=1)
    with pytest.raises(ExportError, match="--video-env all"):
        episodes_of(read_recording(path), videos=True)
    # And without asking for frames, a recording of one world is a dataset of numbers like any other.
    assert not any(episode.has_video for episode in episodes_of(read_recording(path)))


# ------------------------------------------------------------------ the three formats


def test_every_format_carries_the_frames_it_can_and_round_trips_them(tmp_path: Path) -> None:
    """A dataset's pictures reach all three copies, and the two that store pixels store them exactly.

    LeRobot writes a video per view per episode, which is a codec away from the frames; HDF5 and Zarr store the
    renderer's own uint8 bytes, so their copy is the frames themselves. The exactness is the point of the second pair:
    a study that measures a model's pixels wants the pixels the renderer produced, and re-encoding them here would be a
    second lossy hop on frames the recording already paid one for.
    """
    path = _recording(tmp_path)
    dataset = dataset_of(read_recording(path), ActionSpace.JOINT, ActionRepresentation.ABSOLUTE, videos=True)
    assert dataset.videos == VIEWS
    assert dataset.num_videos == 2 * len(VIEWS), "one video per view per episode"

    write_dataset(dataset, tmp_path / "lerobot", "lerobot")
    info = read_info(tmp_path / "lerobot")
    assert info["total_videos"] == 4
    assert info["features"][video_key("wrist")]["dtype"] == "video"
    assert info["features"][video_key("wrist")]["shape"] == [HEIGHT, WIDTH, 3]
    assert info["features"][video_key("wrist")]["video_info"]["video.fps"] == 30.0
    for index in (0, 1):
        for view in VIEWS:
            assert video_file(tmp_path / "lerobot", view, index).exists()

    for file_format in ("hdf5", "zarr"):
        root = write_dataset(dataset, tmp_path / file_format, file_format)
        assert read_manifest(root)["videos"] != {}, "a copy that holds pictures says so in its own manifest"
        back = read_dataset(root)
        assert back.num_episodes == dataset.num_episodes
        assert sorted(back.videos) == sorted(VIEWS), "the views did not survive the copy"
        for original, restored in zip(dataset.rows, back.rows, strict=True):
            np.testing.assert_array_equal(restored.state, original.state)
            np.testing.assert_array_equal(restored.action, original.action)
            assert restored.video is not None and sorted(restored.video) == sorted(original.video)
            for view, frames in original.video.items():
                # Byte for byte: this is the renderer's own output and not a codec's impression of it.
                np.testing.assert_array_equal(restored.video[view], frames)

    # And a dataset of numbers is still an ordinary dataset in every one of them.
    for file_format in ("hdf5", "zarr"):
        numbers = write_dataset(dataset.without_videos(), tmp_path / f"{file_format}-numbers", file_format)
        assert read_manifest(numbers)["videos"] == {}, "the copy that holds no pictures says it holds none"
        back = read_dataset(numbers)
        assert back.num_episodes == dataset.num_episodes and not back.videos


def test_a_video_round_trips_through_the_lerobot_copy(tmp_path: Path) -> None:
    """Lossy on the pixels and exact on everything else, which is what a video is."""
    path = _recording(tmp_path)
    dataset = dataset_of(read_recording(path), ActionSpace.JOINT, ActionRepresentation.ABSOLUTE, videos=True)
    root = write_dataset(dataset, tmp_path / "lerobot", "lerobot")

    back = read_dataset(root)
    # The views come back in the order LeRobot's own metadata declares them, which is alphabetical; what matters is
    # that they are all there and that every episode has one.
    assert sorted(back.videos) == sorted(VIEWS) and back.num_videos == dataset.num_videos
    for original, restored in zip(dataset.rows, back.rows, strict=True):
        np.testing.assert_array_equal(restored.state, original.state)
        np.testing.assert_array_equal(restored.action, original.action)
        assert restored.video is not None and sorted(restored.video) == sorted(original.video)
        for view, frames in original.video.items():
            assert restored.video[view].shape == frames.shape
            difference = np.abs(restored.video[view].astype(np.int16) - frames.astype(np.int16))
            assert difference.max() <= 24, f"{view} is a lossy copy, not a different picture"
            assert difference.mean() <= 4.0, "and the flat channels survive it almost exactly"


def test_the_writer_refuses_episodes_that_disagree_about_their_videos(tmp_path: Path) -> None:
    """One video per view per episode is the layout's rule, so a dataset whose episodes differ cannot be read."""
    dataset = dataset_of(
        read_recording(_recording(tmp_path)), ActionSpace.JOINT, ActionRepresentation.ABSOLUTE, videos=True
    )
    from dataclasses import replace

    partial = replace(dataset, rows=(dataset.rows[0], replace(dataset.rows[1], video=None)))
    with pytest.raises(ExportError, match="is absent where episode 0 carries video"):
        write_dataset(partial, tmp_path / "partial", "lerobot")

    fewer = replace(dataset, rows=(dataset.rows[0], replace(dataset.rows[1], video={"wrist": dataset.rows[1].video["wrist"]})))
    with pytest.raises(ExportError, match="where the dataset's views are"):
        write_dataset(fewer, tmp_path / "fewer", "lerobot")


def test_two_views_of_one_size_are_two_videos(tmp_path: Path) -> None:
    """The shipped task's own case: both its cameras are 480x270, and a view is a feature and a directory of its own."""
    path = _recording(tmp_path)
    dataset = dataset_of(read_recording(path), ActionSpace.JOINT, ActionRepresentation.ABSOLUTE, videos=True)
    assert len({size for size in dataset.video_layout.values()}) == 1, "both views are the same size"
    root = write_dataset(dataset, tmp_path / "lerobot", "lerobot")
    assert video_file(root, "wrist", 0).exists() and video_file(root, "scene", 0).exists()

    import imageio.v2 as imageio

    wrist = np.asarray(imageio.mimread(str(video_file(root, "wrist", 0))))
    scene = np.asarray(imageio.mimread(str(video_file(root, "scene", 0))))
    assert abs(float(wrist[..., 2].mean()) - float(scene[..., 2].mean())) > 20.0, "two views, two pictures"


def test_a_lerobot_copy_that_lost_a_video_is_refused(tmp_path: Path) -> None:
    """A reader that found only the parquet would return a dataset that looks complete and has no pictures in it."""
    path = _recording(tmp_path)
    dataset = dataset_of(read_recording(path), ActionSpace.JOINT, ActionRepresentation.ABSOLUTE, videos=True)
    root = write_dataset(dataset, tmp_path / "lerobot", "lerobot")
    video_file(root, "wrist", 1).unlink()

    with pytest.raises(ExportError, match="names its videos by episode"):
        read_dataset(root)


# ------------------------------------------------------------------ the container's own rules


def _episode(**overrides) -> Episode:
    settings = {
        "index": 0,
        "arm_count": 1,
        "state_joint": np.zeros((3, 2), dtype=np.float32),
        "state_gripper": np.zeros((3, 1), dtype=np.float32),
        "action_joint": np.zeros((3, 2), dtype=np.float32),
        "action_gripper": np.zeros((3, 1), dtype=np.float32),
        "video": {"wrist": np.zeros((3, HEIGHT, WIDTH, 3), dtype=np.uint8)},
    }
    settings.update(overrides)
    return Episode(**settings)


@pytest.mark.parametrize(
    ("frames", "match"),
    [
        # A frame count that is not the episode's is caught by the container's own step check, which names every channel
        # it counted - the video among them.
        (np.zeros((2, HEIGHT, WIDTH, 3), dtype=np.uint8), r"same number of steps.*video\[wrist\]': 2"),
        (np.zeros((3, HEIGHT, WIDTH), dtype=np.uint8), "uint8, got"),
        (np.zeros((3, HEIGHT, WIDTH, 3), dtype=np.float32), "uint8, got"),
        (np.zeros((3, HEIGHT, WIDTH, 4), dtype=np.uint8), "uint8, got"),
    ],
)
def test_frames_that_cannot_be_a_video_of_the_episode_are_refused(frames, match) -> None:
    with pytest.raises(ExportError, match=match):
        _episode(video={"wrist": frames})


def test_a_view_that_cannot_be_a_directory_is_refused() -> None:
    with pytest.raises(ExportError, match="free of '/'"):
        _episode(video={"a/b": np.zeros((3, HEIGHT, WIDTH, 3), dtype=np.uint8)})


def test_an_episode_with_no_video_says_so() -> None:
    episode = _episode(video=None)
    assert not episode.has_video
    assert episode.video is None


def test_the_manifest_declares_the_videos_a_copy_holds(tmp_path: Path) -> None:
    """Which is how a reader of an HDF5 copy learns it holds numbers, without opening a video directory that is absent."""
    path = _recording(tmp_path)
    dataset = dataset_of(read_recording(path), ActionSpace.JOINT, ActionRepresentation.ABSOLUTE, videos=True)
    manifest = dataset.to_dict()
    assert manifest["videos"]["wrist"] == {"shape": [HEIGHT, WIDTH, 3], "fps": 30.0}
    assert dataset.without_videos().to_dict()["videos"] == {}

    root = write_dataset(dataset, tmp_path / "lerobot", "lerobot")
    stored = json.loads((root / "meta" / "open_scaling_law.json").read_text(encoding="utf-8"))
    assert stored["videos"] == manifest["videos"]


def test_a_dataset_without_videos_is_written_by_the_video_writer_too(tmp_path: Path) -> None:
    """A collection that kept no frames is an ordinary LeRobot dataset, with ``total_videos`` 0."""
    path = _recording(tmp_path, frame_envs=1)
    dataset = dataset_of(read_recording(path), ActionSpace.JOINT, ActionRepresentation.ABSOLUTE)
    assert not dataset.videos and dataset.num_videos == 0
    root = LeRobotWriter().write(dataset, tmp_path / "lerobot")
    assert read_info(root)["total_videos"] == 0
    assert not (root / "videos").exists()
    assert read_dataset(root).num_episodes == dataset.num_episodes
