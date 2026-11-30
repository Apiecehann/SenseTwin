"""Real RRD/HDF5 bytes, causal metadata, and the tensors given to ACT."""
from dataclasses import replace

import h5py
import numpy as np
import pytest
import torch

from export.episode import ArmSpec, ObservationBlock, RobotSpec
from export.record import BatchStep
from export.readers import read_dataset
from export.readers.recording import dataset_from_recording
from export.spaces import ActionSpace
from export.representations import ActionRepresentation
from export.writers import write_dataset
from policy.data import samples_from
from policy.encoders import EncoderCfg, SensorsCfg
from recording.recorder import RunRecorder
from recording.schema import EpisodeEvent, RecordingError

SPEC = {"group": "depth", "source": "scene", "shape": [2, 3, 2],
        "dtype": "float32", "units": "m,valid", "coordinate_frame": "ray_distance",
        "privileged": False}
ROBOT = RobotSpec("fixture", (ArmSpec("arm", ("j0",), ("finger",), ("gripper",)),))
BLOCK = ObservationBlock("policy.q", ("policy.q",))


def row(index):
    value = np.array([[index], [index + 10]], np.float32)
    return BatchStep(np.arange(2), value, value, value, np.ones((2, 1), np.float32),
                     observation=value, observation_blocks=(BLOCK,))


def sample(step):
    values = np.ones((2, 2, 3, 2), np.float32)
    values[0, ..., 0] = .5 + step
    values[1, ..., 0] = 1.5 + step
    # A slow sensor holds the first acquisition while decisions advance.
    timing = np.tile([0., 0., step / 30., 1.], (2, 1))
    pose = np.tile([0., 0., 0., 0., 0., 0., 1.], (2, 1))
    return {"depth:scene": {"values": values, "timing": timing, "pose": pose}}


def recorder(path):
    return RunRecorder(path, robot=ROBOT, fps=30, num_envs=2, observation_blocks=(BLOCK,),
                       sensors={"depth:scene": SPEC})


def test_rrd_hdf5_and_training_keep_worlds_masks_and_acquisition_times(tmp_path):
    writer = recorder(tmp_path / "recording.rrd")
    for step in range(3):
        writer.log_row(row(step))
        writer.log_sensed(sample(step))
    writer.log_episodes([EpisodeEvent(env_id=i, index=i, length=3, success=True) for i in range(2)])
    writer.close()
    dataset = dataset_from_recording(writer.path, ActionSpace.JOINT, ActionRepresentation.ABSOLUTE)
    path = write_dataset(dataset, tmp_path / "hdf5", "hdf5")
    with h5py.File(path) as handle:
        series = handle["episode_0001/observation.sensors/depth:scene"]
        np.testing.assert_array_equal(series["values"][:, 0, 0, 0], [1.5, 2.5, 3.5])
        np.testing.assert_array_equal(series["timing"][:, 0], [0, 0, 0])
        assert series["values"].dtype == np.float32
    loaded = read_dataset(path, "hdf5")
    config = SensorsCfg(encoders=(EncoderCfg(source="scene", group="depth",
                       name="policy.metric_encoder:MetricEncoder", in_chans=2),))
    data = samples_from(loaded, sensors=config)
    batch = data.gather(torch.tensor([0, 4]), 2)
    assert batch.sensed()["depth"].shape == (2, 1, 2, 3, 2)
    np.testing.assert_array_equal(batch.sensed()["depth"][:, 0, 0, 0, 0], [.5, 2.5])
    kept, held = data.split(validation_fraction=.5, seed=42)
    assert kept.sensed_frames is not None and held.sensed_frames is not None
    with pytest.raises(ValueError, match="does not support"):
        write_dataset(loaded, tmp_path / "zarr", "zarr")
    missing = replace(loaded, rows=(replace(loaded.rows[0], sensed={}),))
    with pytest.raises(ValueError, match="lacks required"):
        samples_from(missing, sensors=config)


def test_missing_future_and_duplicate_samples_fail_before_writing(tmp_path):
    writer = recorder(tmp_path / "recording.rrd")
    writer.log_row(row(0))
    with pytest.raises(RecordingError, match="missing"):
        writer.log_row(row(1))
    with pytest.raises(RecordingError, match="differ"):
        writer.log_sensed({})
    bad = sample(0)
    bad["depth:scene"]["timing"][:, 0] = 1
    with pytest.raises(RecordingError, match="after"):
        writer.log_sensed(bad)
    bad = sample(0)
    bad["depth:scene"]["values"] = bad["depth:scene"]["values"].astype(np.float64)
    with pytest.raises(RecordingError, match="dtype"):
        writer.log_sensed(bad)
    writer.log_sensed(sample(0))
    with pytest.raises(RecordingError, match="already"):
        writer.log_sensed(sample(0))
    writer.close()

def test_raw_rgb_is_shared_by_archive_and_training_without_jpeg_loss(tmp_path):
    from policy.data_frames import frames_from
    spec = {**SPEC, "group": "camera", "shape": [2, 3, 3],
            "dtype": "uint8", "units": "sRGB", "coordinate_frame": "image"}
    writer = RunRecorder(tmp_path / "rgb.rrd", robot=ROBOT, fps=30,
                         num_envs=2, observation_blocks=(BLOCK,),
                         sensors={"camera:scene": spec})
    rgb = np.arange(36, dtype=np.uint8).reshape(2, 2, 3, 3)
    for step in range(3):
        writer.log_row(row(step))
        item = sample(step)["depth:scene"]
        writer.log_sensed({"camera:scene": {**item, "values": rgb + step}})
    writer.log_episodes([EpisodeEvent(env_id=i, index=i, length=3, success=True)
                         for i in range(2)])
    writer.close()
    source = dataset_from_recording(writer.path, ActionSpace.JOINT,
                                    ActionRepresentation.ABSOLUTE)
    path = write_dataset(source, tmp_path / "rgb-hdf5", "hdf5")
    loaded = read_dataset(path, "hdf5")
    frames = frames_from(loaded, ("scene",))
    np.testing.assert_array_equal(frames.episodes[1]["scene"][2], rgb[1] + 2)
    broken = replace(loaded, rows=(loaded.rows[0], replace(loaded.rows[1], sensed={})))
    with pytest.raises(ValueError, match="lacks required raw camera"):
        frames_from(broken, ("scene",))
