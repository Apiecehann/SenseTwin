"""Storage classification for sensed arrays."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from sensetwin.envs.sensed import sensed_specs
from sensetwin.learning.recording.recorder_sensed import sensed_channels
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
