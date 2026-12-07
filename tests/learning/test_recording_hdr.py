"""HDR is a diagnostic camera product, not a dataset channel."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sensetwin.learning.export.episode import ArmSpec, RobotSpec
from sensetwin.learning.export.readers.recording import (
    dataset_from_recording,
)
from sensetwin.learning.export.record import BatchStep
from sensetwin.learning.export import (
    ActionRepresentation,
    ActionSpace,
    write_dataset,
)
from sensetwin.learning.recording import (
    ENCODING_RAW,
    EpisodeEvent,
    RunRecorder,
    read_recording,
)


def _robot() -> RobotSpec:
    return RobotSpec(
        name="probe",
        arms=(
            ArmSpec(
                name="arm",
                joint_names=("joint",),
                gripper_joint_names=("finger",),
                gripper_command_names=("gripper",),
            ),
        ),
    )


def _step() -> BatchStep:
    return BatchStep(
        env_ids=np.asarray([0], dtype=np.int64),
        joint_position=np.zeros((1, 1), dtype=np.float32),
        gripper_position=np.zeros((1, 1), dtype=np.float32),
        action_joint=np.ones((1, 1), dtype=np.float32),
        action_gripper=np.ones((1, 1), dtype=np.float32),
    )


def test_rrd_round_trips_float32_hdr_separately(
    tmp_path: Path,
) -> None:
    rgb = np.arange(2 * 2 * 3, dtype=np.uint8).reshape(1, 2, 2, 3)
    hdr = np.arange(
        12,
        dtype=np.float32,
    ).reshape(1, 2, 2, 3) / 4.0
    recorder = RunRecorder(
        tmp_path / "run.rrd",
        robot=_robot(),
        fps=30.0,
        num_envs=1,
        cameras={"scene": ("rgb", "rgb_hdr")},
        frame_encoding=ENCODING_RAW,
    )

    recorder.log_row(_step())
    recorder.log_cameras(
        {"scene": {"rgb": rgb, "rgb_hdr": hdr}}
    )
    manifest = recorder.close()
    reading = read_recording(recorder.path)

    assert reading.hdr["scene"][0].dtype == np.float32
    assert np.array_equal(reading.hdr["scene"][0], hdr)
    assert np.array_equal(reading.frame("scene", 0), rgb[0])
    assert reading.schema.camera("scene").product_role(
        "rgb_hdr"
    ) == "diagnostic"
    assert "rgb_hdr" not in {
        channel.name for channel in reading.schema.channels
    }
    assert manifest["camera_products"]["scene"][1]["role"] == (
        "diagnostic"
    )


def test_training_datasets_exclude_hdr_diagnostic(
    tmp_path: Path,
) -> None:
    rgb = np.arange(12, dtype=np.uint8).reshape(1, 2, 2, 3)
    hdr = rgb.astype(np.float32) / 255.0
    recorder = RunRecorder(
        tmp_path / "run.rrd",
        robot=_robot(),
        fps=30.0,
        num_envs=1,
        cameras={"scene": ("rgb", "rgb_hdr")},
        frame_encoding=ENCODING_RAW,
    )
    recorder.log_row(_step())
    recorder.log_cameras(
        {"scene": {"rgb": rgb, "rgb_hdr": hdr}}
    )
    recorder.log_episodes(
        [
            EpisodeEvent(
                env_id=0,
                index=0,
                length=1,
                success=True,
            )
        ]
    )
    recorder.close()

    dataset = dataset_from_recording(
        recorder.path,
        ActionSpace.JOINT,
        ActionRepresentation.ABSOLUTE,
        videos=True,
    )
    assert dataset.videos == ("scene",)

    hdf5 = write_dataset(dataset, tmp_path / "hdf5", "hdf5")
    zarr_path = write_dataset(dataset, tmp_path / "zarr", "zarr")
    lerobot = write_dataset(dataset, tmp_path / "lerobot", "lerobot")

    import h5py
    import zarr

    with h5py.File(hdf5, "r") as handle:
        image_keys = [
            key
            for key in handle["episode_0000"]
            if key.startswith("observation.images.")
        ]
    assert image_keys == ["observation.images.scene"]

    root = zarr.open_group(zarr_path, mode="r")
    assert "observation.images.rgb_hdr" not in root["episode_0000"]

    import json

    info = json.loads(
        (lerobot / "meta" / "info.json").read_text(encoding="utf-8")
    )
    assert "observation.images.rgb_hdr" not in info["features"]
    assert (
        lerobot
        / "videos"
        / "chunk-000"
        / "observation.images.scene"
        / "episode_000000.mp4"
    ).is_file()
