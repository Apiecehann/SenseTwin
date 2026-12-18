"""Force telemetry remains independently testable without a renderer."""

from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.envs.sensed import _ee_speed_per_env, read_sensed
from tests.envs.test_force_snapshot import _env


def test_scalar_force_cannot_produce_observed_audio():
    env, _, _ = _env()
    specs = {"audio:mic": {"modality": "audio_mel", "source": "mic"}}
    with pytest.raises(RuntimeError, match="PBR"):
        read_sensed(env, specs)


def test_declared_audio_without_robot_speed_source_fails() -> None:
    env, _, _ = _env()
    del env.scene["robot"]

    with pytest.raises(RuntimeError, match="robot speed data"):
        _ee_speed_per_env(env)


def test_audio_velocity_conversion_failure_keeps_cause() -> None:
    env, _, _ = _env()
    failure = RuntimeError("CUDA out of memory")

    class BrokenArray:
        def detach(self):
            raise failure

    env.scene["robot"].data.body_link_lin_vel_w = BrokenArray()

    with pytest.raises(RuntimeError, match="convert audio robot") as caught:
        _ee_speed_per_env(env)
    assert caught.value.__cause__ is failure


def test_declared_audio_without_velocity_or_pose_fails() -> None:
    env, _, _ = _env()
    env.scene["robot"].data = SimpleNamespace()

    with pytest.raises(RuntimeError, match="neither linear velocity"):
        _ee_speed_per_env(env)


def test_audio_velocity_shape_failure_is_not_zero_speed() -> None:
    env, _, _ = _env()
    env.scene["robot"].data.body_link_lin_vel_w = np.zeros(
        (2, 3), dtype=np.float32
    )

    with pytest.raises(ValueError, match="must have shape"):
        _ee_speed_per_env(env)
