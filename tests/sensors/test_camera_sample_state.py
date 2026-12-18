"""Branch regressions for acquisition-time camera cache state."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.vision.camera_sample import (
    reset_camera_sample,
    sample_camera,
)
from sensetwin.sensors.vision.lens import LensModel


def _lens() -> LensModel:
    return LensModel(
        mode="perspective",
        focal_length=24.0,
        horizontal_aperture=24.0,
        width=2,
        height=2,
    )


def _sensor(*, depth: bool = True) -> SimpleNamespace:
    output = {
        "rgb": np.ones((2, 2, 2, 3), dtype=np.uint8),
    }
    if depth:
        output["depth"] = np.ones((2, 2, 2), dtype=np.float32)
    return SimpleNamespace(
        frame=np.array([1, 1]),
        _timestamp_last_update=np.array([0.5, 0.5]),
        _timestamp=np.array([1.0, 1.0]),
        cfg=SimpleNamespace(spawn=SimpleNamespace(clipping_range=(0.05, 5.0))),
        data=SimpleNamespace(
            pos_w=np.zeros((2, 3), dtype=np.float32),
            quat_w_opengl=np.tile([0, 0, 0, 1], (2, 1)).astype(np.float32),
            output=output,
        ),
    )


def _frames(
    monkeypatch: pytest.MonkeyPatch,
    sensor: SimpleNamespace,
) -> None:
    def read(_: object) -> tuple[np.ndarray, np.ndarray | None]:
        output = sensor.data.output
        depth = output.get("depth")
        return (
            output["rgb"].copy(),
            None if depth is None else depth.copy(),
        )

    monkeypatch.setattr(
        "sensetwin.sensors.vision.camera_sample_state.frames_from_sensor",
        read,
    )


def test_native_depth_cache_refreshes_only_changed_environments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sensor = _sensor()
    _frames(monkeypatch, sensor)
    first = sample_camera(sensor, _lens(), 1.0)
    sensor.data.output["rgb"][:] = 9
    sensor.data.output["depth"][:] = 2.0
    sensor.frame = np.array([1, 2])

    second = sample_camera(sensor, _lens(), 1.0)

    assert np.all(first.rgb[0] == 1)
    assert np.all(second.rgb[0] == 1)
    assert np.all(second.rgb[1] == 9)
    assert np.all(second.depth[0] == 1)
    assert np.all(second.depth[1] == 2)


def test_missing_native_depth_can_disable_bvh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sensor = _sensor(depth=False)
    _frames(monkeypatch, sensor)

    sample = sample_camera(
        sensor,
        _lens(),
        1.0,
        allow_bvh_depth=False,
    )

    assert sample.depth is None


def test_bvh_depth_is_cast_once_and_reused_until_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sensor = _sensor(depth=False)
    _frames(monkeypatch, sensor)
    calls: list[int | None] = []

    def cast(*args: object, **kwargs: object) -> np.ndarray:
        calls.append(kwargs["step_id"])
        return np.ones((2, 2, 2), dtype=np.float32)

    monkeypatch.setattr(
        "sensetwin.sensors.vision.bvh_depth.cast_bvh_depth",
        cast,
    )
    sample_camera(sensor, _lens(), 1.0, step_id=4)
    sample_camera(sensor, _lens(), 1.0, step_id=5)
    sensor.frame = np.array([2, 2])
    sample_camera(sensor, _lens(), 1.0, step_id=6)

    assert calls == [4, 6]


def test_bvh_depth_failure_aborts_instead_of_absent_measurement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sensor = _sensor(depth=False)
    _frames(monkeypatch, sensor)

    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("no BVH")

    monkeypatch.setattr(
        "sensetwin.sensors.vision.bvh_depth.cast_bvh_depth",
        fail,
    )
    with pytest.raises(RuntimeError, match="no BVH"):
        sample_camera(sensor, _lens(), 1.0)


def test_bvh_depth_none_result_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sensor = _sensor(depth=False)
    _frames(monkeypatch, sensor)
    monkeypatch.setattr(
        "sensetwin.sensors.vision.bvh_depth.cast_bvh_depth",
        lambda *args, **kwargs: None,
    )
    with pytest.raises(RuntimeError, match="returned no measurement"):
        sample_camera(sensor, _lens(), 1.0)


def test_depth_availability_change_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sensor = _sensor()
    _frames(monkeypatch, sensor)
    sample_camera(sensor, _lens(), 1.0)
    del sensor.data.output["depth"]

    with pytest.raises(ValueError, match="availability changed"):
        sample_camera(sensor, _lens(), 1.0, allow_bvh_depth=False)


@pytest.mark.parametrize("decision_time", [-1.0, np.nan, np.inf])
def test_invalid_decision_time_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    decision_time: float,
) -> None:
    sensor = _sensor()
    _frames(monkeypatch, sensor)
    with pytest.raises(ValueError, match="decision time"):
        sample_camera(sensor, _lens(), decision_time)


def test_future_acquisition_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sensor = _sensor()
    sensor._timestamp_last_update = np.array([2.0, 2.0])
    _frames(monkeypatch, sensor)
    with pytest.raises(ValueError, match="acquisition is later"):
        sample_camera(sensor, _lens(), 1.0)


def test_nonfinite_pose_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sensor = _sensor()
    sensor.data.pos_w[0, 0] = np.nan
    _frames(monkeypatch, sensor)
    with pytest.raises(ValueError, match="non-finite acquisition pose"):
        sample_camera(sensor, _lens(), 1.0)


def test_depth_profile_uses_per_environment_seed_only_on_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sensor = _sensor()
    _frames(monkeypatch, sensor)
    seeds: list[int] = []
    monkeypatch.setattr(
        "sensetwin.sensors.vision.realsense_depth.resolve_depth_profile",
        lambda *args, **kwargs: "d435",
    )

    def apply(
        depth: np.ndarray,
        lens: LensModel,
        *,
        profile: str,
        rgb: np.ndarray,
        seed: int,
    ) -> np.ndarray:
        seeds.append(seed)
        return depth + seed * 1e-6

    monkeypatch.setattr(
        "sensetwin.sensors.vision.realsense_depth.apply_realsense_depth_model",
        apply,
    )
    first = sample_camera(
        sensor, _lens(), 1.0, depth_profile="d435", view_name="scene",
    )
    sensor.frame = np.array([1, 2])
    second = sample_camera(
        sensor, _lens(), 1.0, depth_profile="d435", view_name="scene",
    )

    assert len(seeds) == 3
    assert np.array_equal(first.depth[0], second.depth[0])
    assert seeds[0] != seeds[1]


def test_reset_marks_selected_environment_for_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sensor = _sensor()
    _frames(monkeypatch, sensor)
    sample_camera(sensor, _lens(), 1.0)

    reset_camera_sample(sensor, env_ids=[0])

    cache = getattr(sensor, "_osl_camera_sample")
    assert cache["frames"][0] == -1
    assert cache["frames"][1] == 1
