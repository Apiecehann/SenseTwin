"""Camera D2H selection and recording-scope mapping."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.learning.recording.recorder_frames import FramesMixin
from sensetwin.learning.recording.schema import RecordingError
from sensetwin.sensors.vision.camera import frames_from_sensor
from sensetwin.sensors.vision.camera_sample import CameraSample


class _DeviceArray:
    transfers: list[int] = []

    def __init__(self, values: np.ndarray) -> None:
        self.values = values
        self.shape = values.shape

    def __getitem__(self, index: object) -> "_DeviceArray":
        return _DeviceArray(self.values[index])

    def to(self, device: str) -> "_DeviceArray":
        assert device == "cpu"
        type(self).transfers.append(int(self.values.size))
        return self

    def numpy(self) -> np.ndarray:
        return self.values

    def astype(self, dtype: object) -> np.ndarray:
        return self.values.astype(dtype)


def _frame_sensor(
    monkeypatch: pytest.MonkeyPatch,
    rgb: np.ndarray,
) -> _DeviceArray:
    import sensetwin.sensors.vision.camera as camera_module

    device_rgb = _DeviceArray(rgb)
    sensor = SimpleNamespace(
        data=SimpleNamespace(output={}),
    )
    monkeypatch.setattr(camera_module, "level_camera", lambda _: None)
    monkeypatch.setattr(camera_module, "frame_rgb", lambda _: device_rgb)
    monkeypatch.setattr(camera_module, "installed_lens", lambda _: object())
    return device_rgb


def test_frame_selection_happens_before_d2h(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _DeviceArray.transfers.clear()
    rgb = np.arange(4 * 2 * 3 * 3, dtype=np.uint8).reshape(4, 2, 3, 3)
    _frame_sensor(monkeypatch, rgb)
    sensor = SimpleNamespace(data=SimpleNamespace(output={}))

    output, depth = frames_from_sensor(sensor, env_ids=(2, 0))

    assert depth is None
    assert np.array_equal(output, rgb[[2, 0]])
    assert _DeviceArray.transfers == [2 * 2 * 3 * 3]


def test_frame_defaults_to_the_full_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rgb = np.arange(2 * 2 * 3 * 3, dtype=np.uint8).reshape(2, 2, 3, 3)
    _frame_sensor(monkeypatch, rgb)
    sensor = SimpleNamespace(data=SimpleNamespace(output={}))

    output, _ = frames_from_sensor(sensor)

    assert np.array_equal(output, rgb)


def test_frame_selection_rejects_invalid_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rgb = np.zeros((2, 2, 3, 3), dtype=np.uint8)
    _frame_sensor(monkeypatch, rgb)
    sensor = SimpleNamespace(data=SimpleNamespace(output={}))

    with pytest.raises(ValueError, match="duplicates"):
        frames_from_sensor(sensor, env_ids=(1, 1))
    with pytest.raises(ValueError, match="outside"):
        frames_from_sensor(sensor, env_ids=(2,))


def test_camera_sample_values_selects_before_copy() -> None:
    rgb = np.arange(3 * 2 * 3 * 3, dtype=np.uint8).reshape(3, 2, 3, 3)
    sample = CameraSample(
        rgb=rgb,
        depth=None,
        pose=np.zeros((3, 7), dtype=np.float32),
        timing=np.zeros((3, 4), dtype=np.float64),
        lens=object(),
    )

    selected = sample.values("rgb", env_ids=(2, 0))

    assert np.array_equal(selected, rgb[[2, 0]])
    assert selected.flags.c_contiguous


def test_recording_maps_selected_env_to_frame_slot() -> None:
    recorder = object.__new__(FramesMixin)
    recorder.schema = SimpleNamespace(num_envs=4, frame_envs=1)
    recorder.env_index = 2

    assert recorder._frame_slots((3, 2)) == {2: 1}
    assert recorder.frame_env_ids == (2,)


def test_recording_rejects_frames_without_target_env() -> None:
    recorder = object.__new__(FramesMixin)
    recorder.schema = SimpleNamespace(num_envs=4, frame_envs=1)
    recorder.env_index = 2

    with pytest.raises(RecordingError, match="omit"):
        recorder._frame_slots((0, 1))
