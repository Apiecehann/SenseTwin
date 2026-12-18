"""Storage classification for sensed arrays."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.envs.sensed import sensed_specs
from sensetwin.learning.recording.recorder_sensed import sensed_channels
from scripts.collect_capture import _Capture
from scripts.collect_wave import CollectWave, CollectionSession


def _env() -> SimpleNamespace:
    lens = SimpleNamespace(
        height=8,
        width=12,
        to_dict=lambda: {"type": "pinhole"},
    )
    sensors = SimpleNamespace(
        modalities=("rgb",),
        observe=("scene",),
        tactile_observe=("pad_left",),
        audio_observe=("mic",),
        record_samples=True,
        resolved_mounts=lambda: (
            SimpleNamespace(name="scene", lens=lens),
        ),
        entry=lambda name: SimpleNamespace(
            height=4,
            width=5,
            n_mels=6,
        ),
    )
    return SimpleNamespace(cfg=SimpleNamespace(sensors=sensors))


def test_sensed_specs_separate_frame_and_scalar_storage() -> None:
    specs = sensed_specs(_env())

    assert specs["camera:scene"]["storage"] == "frame"
    assert specs["tactile:pad_left"]["storage"] == "frame"
    assert specs["tactile_depth:pad_left"]["storage"] == "scalar"
    assert specs["audio:mic"]["storage"] == "scalar"
    scalar = sensed_specs(_env(), storage="scalar")
    assert set(scalar) == {
        "tactile_depth:pad_left",
        "audio:mic",
    }


def test_recording_rejects_frame_sensor_channels() -> None:
    with pytest.raises(ValueError, match="camera path"):
        sensed_channels(
            {
                "camera:scene": {
                    "group": "camera",
                    "source": "scene",
                    "storage": "frame",
                    "shape": [8, 12, 3],
                }
            }
        )


def test_collection_does_not_duplicate_frame_values() -> None:
    specs = {
        "camera:scene": {
            "source": "scene",
            "modality": "rgb",
            "storage": "frame",
        },
        "tactile:pad_left": {
            "source": "pad_left",
            "modality": "tactile_rgb",
            "storage": "frame",
        },
        "tactile_depth:pad_left": {
            "source": "pad_left",
            "modality": "tactile_depth",
            "storage": "scalar",
        },
    }
    cfg = SimpleNamespace(
        sensors=SimpleNamespace(observe=("scene",)),
    )
    session = CollectionSession(
        args=SimpleNamespace(),
        env=SimpleNamespace(),
        cfg=cfg,
        specs=specs,
        ep_recorder=SimpleNamespace(),
        controller=SimpleNamespace(),
        trial_plan=SimpleNamespace(),
        num_envs=1,
        target_eps=1,
        started_at=0.0,
    )

    wave = CollectWave(session, ((0, 0),), 0)

    assert set(wave.sensed_buf[0]) == {"tactile_depth:pad_left"}
    assert set(wave.cam_buf[0]) == {"scene", "pad_left"}


class _CountedCopy(np.ndarray):
    """An array that records how often ``copy`` is called on it."""

    def __new__(
        cls,
        data: np.ndarray,
        name: str,
        seen: dict[str, int],
    ) -> "_CountedCopy":
        view = np.asarray(data).view(cls)
        view._name = name
        view._seen = seen
        return view

    def __array_finalize__(self, source: object) -> None:
        if source is None:
            return
        self._name = getattr(source, "_name", "")
        self._seen = getattr(source, "_seen", {})

    def copy(self, order: str = "C") -> np.ndarray:
        self._seen[self._name] = self._seen.get(self._name, 0) + 1
        return np.array(self, copy=True, order=order)


def test_read_sensed_resolves_audio_pose_before_ingest(monkeypatch) -> None:
    from sensetwin.envs import sensed

    class Sensor:
        cfg = SimpleNamespace(bind="", pos=(1.0, 2.0, 3.0),
                              rot=(0.0, 0.0, 0.0, 1.0))

        def __init__(self):
            self.ingest_pose = None

        def set_pose_w(self, pose):
            self.pose = pose

        def ingest(self, now, force, speed):
            self.ingest_pose = self.pose.copy()

        def frames_mel(self):
            return np.zeros((1, 6, 16, 1), dtype=np.float32)

        def pose_w(self):
            return self.pose.copy()

    sensor = Sensor()
    live = SimpleNamespace(
        observer=SimpleNamespace(mics=[SimpleNamespace(id="mic")]),
        advance=lambda batch: sensor.ingest(0, 0, 0))
    runtime = SimpleNamespace(live_audio=live, live_batch=lambda: object())
    env = SimpleNamespace(
        _automatic_contact_runtime=runtime,
        num_envs=1,
        scene={"audio_mic": sensor},
        cfg=SimpleNamespace(
            sim=SimpleNamespace(dt=0.02),
            sensors=SimpleNamespace(resolved_mounts=lambda: ()),
        ),
        sim=SimpleNamespace(get_physics_step_count=lambda: 5),
    )
    monkeypatch.setattr(
        sensed, "_contact_force_per_env", lambda env: np.array([3.0])
    )
    monkeypatch.setattr(
        sensed, "_ee_speed_per_env", lambda env: np.array([0.5])
    )
    result = sensed.read_sensed(env, {
        "audio:mic": {"modality": "audio_mel", "source": "mic"}
    })
    expected = np.array([[1, 2, 3, 0, 0, 0, 1]], dtype=np.float32)
    np.testing.assert_allclose(sensor.ingest_pose, expected)
    np.testing.assert_allclose(result["audio:mic"]["pose"], expected)
    assert not np.allclose(result["audio:mic"]["pose"], 0.0)


def test_capture_copies_a_frame_only_once() -> None:
    """A frame sensor's arrays belong to the camera buffer alone."""
    seen: dict[str, int] = {}
    spec = SimpleNamespace(observe=("scene",))
    session = CollectionSession(
        args=SimpleNamespace(),
        env=SimpleNamespace(),
        cfg=SimpleNamespace(),
        specs={
            "camera:scene": {
                "source": "scene",
                "modality": "rgb",
                "storage": "frame",
            },
            "tactile_depth:pad_left": {
                "source": "pad_left",
                "modality": "tactile_depth",
                "storage": "scalar",
            },
        },
        ep_recorder=SimpleNamespace(),
        controller=SimpleNamespace(),
        trial_plan=SimpleNamespace(),
        num_envs=1,
        target_eps=1,
        started_at=0.0,
    )
    wave = CollectWave(session, ((0, 0),), 0)

    def counted(
        name: str,
        shape: tuple[int, ...],
        dtype: type,
    ) -> "_CountedCopy":
        return _CountedCopy(np.zeros(shape, dtype=dtype), name, seen)

    capture = _Capture(
        sensed={
            "camera:scene": {
                "values": counted("frame_values", (1, 8, 12, 3), np.uint8),
                "timing": counted("frame_timing", (1, 4), np.float64),
                "pose": counted("frame_pose", (1, 7), np.float32),
            },
            "tactile_depth:pad_left": {
                "values": counted("scalar_values", (1, 8, 12), np.float32),
                "timing": counted("scalar_timing", (1, 4), np.float64),
                "pose": counted("scalar_pose", (1, 7), np.float32),
            },
        },
        forces=np.zeros((1, 6), dtype=np.float32),
        forces_n=np.zeros(1, dtype=np.float32),
        now=0.0,
    )

    wave._buffer_sensors(capture)

    assert seen == {
        "frame_values": 1,
        "frame_timing": 1,
        "frame_pose": 1,
        "scalar_values": 1,
        "scalar_timing": 1,
        "scalar_pose": 1,
    }
    assert len(wave.cam_buf[0]["scene"]) == 1
    assert len(wave.sensed_buf[0]["tactile_depth:pad_left"]["values"]) == 1
