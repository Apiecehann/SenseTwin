"""Contracts for Pi0.5 relative-joint and delta-EEF actions."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sensetwin.learning.policies import (
    ModelController,
    OpenPiServerConfig,
    PI05Config,
    Pi05Policy,
    in_channel,
    read_pi05_config,
)
from scripts.eval_policy_contract import validate_remote_policy


class _Transport:
    def __init__(self, actions: np.ndarray) -> None:
        self.actions = actions
        self.requests: list[dict] = []

    def infer(self, observation):
        self.requests.append(observation)
        return {"actions": self.actions.copy()}

    def close(self) -> None:
        return None


def _policy(
    mode: str,
    actions: np.ndarray,
    *,
    state_dim: int = 8,
    state_group: str = "policy",
    action_dim: int | None = None,
) -> tuple[Pi05Policy, _Transport]:
    configured_action_dim = (
        int(actions.shape[-1]) if action_dim is None else action_dim
    )
    config = PI05Config(
        control_mode=mode,
        state_dim=state_dim,
        action_dim=configured_action_dim,
        chunk_size=int(actions.shape[0]),
        state_group=state_group,
        server=OpenPiServerConfig(max_parallel_requests=1),
    )
    transport = _Transport(actions)
    policy = Pi05Policy(
        config,
        transport_factory=lambda _config: transport,
    )
    return policy, transport


def _camera(batch: int) -> dict[str, torch.Tensor]:
    return {
        "camera": torch.zeros(
            (batch, 2, 4, 4, 3),
            dtype=torch.uint8,
        )
    }


@pytest.mark.parametrize("mode", ["relative_joint", "delta_joint"])
def test_joint_delta_modes_decode_against_inference_state(
    mode: str,
) -> None:
    actions = np.zeros((2, 8), dtype=np.float32)
    actions[:, :7] = 0.25
    actions[:, 7] = 0.02
    policy, _ = _policy(mode, actions)
    base = torch.arange(16, dtype=torch.float32).reshape(2, 8)
    try:
        chunk = policy.act({"policy": base}, _camera(2))
    finally:
        policy.close()
    expected = base[:, :7].numpy() + 0.25
    expected = np.repeat(expected[:, None, :], 2, axis=1)
    np.testing.assert_allclose(chunk[:, :, :7].numpy(), expected)
    assert torch.allclose(chunk[:, :, 7], torch.full((2, 2), 0.02))
    assert policy.space == "joint"
    assert policy.representation == "absolute"


@pytest.mark.parametrize("state_dim", [8, 10])
def test_eef_policy_requests_and_executes_configured_state(
    state_dim: int,
) -> None:
    actions = np.zeros((2, 7), dtype=np.float32)
    policy, transport = _policy(
        "delta_eef",
        actions,
        state_dim=state_dim,
        state_group="eef",
    )
    states = torch.arange(2 * state_dim, dtype=torch.float32)
    states = states.reshape(2, state_dim)
    env = SimpleNamespace(
        num_envs=2,
        device=torch.device("cpu"),
        eef_state_observation=lambda size: states,
    )
    observation = policy.environment_observation(env)
    try:
        chunk = policy.act(observation, _camera(2))
    finally:
        policy.close()
    assert chunk.shape == (2, 2, 7)
    np.testing.assert_array_equal(
        transport.requests[0]["observation/state"],
        states[0].numpy(),
    )
    assert policy.space == "ee"
    assert policy.representation == "delta"


def test_delta_eef_chunk_is_adapted_after_seven_channel_executor() -> None:
    policy, _ = _policy(
        "delta_eef",
        np.zeros((2, 7), dtype=np.float32),
        state_group="eef",
    )
    policy.environment_observation = lambda _env: {
        "eef": torch.zeros((1, 8))
    }
    env = _EefEnv()
    controller = ModelController(
        policy,
        groups=("eef",),
        execute_steps=1,
    )
    try:
        action = controller.act(env)
    finally:
        policy.close()
    assert action.shape == (1, 8)
    assert controller.executor.chunk_size == 2
    assert env.delta_calls == 1


def test_joint_adapter_converts_absolute_gripper_opening() -> None:
    env = _JointEnv()
    chunk = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 0.02]])
    converted = in_channel(
        chunk,
        env,
        space="joint",
        representation="absolute",
        gripper_qpos=True,
    )
    torch.testing.assert_close(converted[:, :7], chunk[:, :7] * 2.0)
    assert converted[0, 7].item() == pytest.approx(0.5)


def test_evaluation_accepts_delta_eef_surfaces() -> None:
    config = PI05Config(
        control_mode="delta_eef",
        state_dim=8,
        action_dim=7,
        state_group="eef",
    )
    env = SimpleNamespace(
        action_manager=SimpleNamespace(total_action_dim=8),
        eef_state_observation=lambda _size: None,
        delta_eef_channels=lambda _actions: None,
    )
    validate_remote_policy(env, config, config.cameras)


def test_evaluation_rejects_missing_delta_eef_surface() -> None:
    config = PI05Config(
        control_mode="delta_eef",
        state_dim=8,
        action_dim=7,
        state_group="eef",
    )
    env = SimpleNamespace(
        action_manager=SimpleNamespace(total_action_dim=8),
        eef_state_observation=lambda _size: None,
    )
    with pytest.raises(ValueError, match="delta_eef_channels"):
        validate_remote_policy(env, config, config.cameras)


def test_pi05_delta_eef_example_config() -> None:
    config = read_pi05_config(
        "configs/policies/pi05_vision_delta_eef.yaml"
    )
    assert config.control_mode == "delta_eef"
    assert config.state_group == "eef"
    assert config.state_dim == 8
    assert config.action_dim == 7
    assert config.eef_state_mode == "quat_xyzw_8"


class _EefEnv:
    def __init__(self) -> None:
        self.num_envs = 1
        self.device = torch.device("cpu")
        self.delta_calls = 0
        self.observation_manager = SimpleNamespace(
            group_obs_dim={"eef": 8},
            compute_group=lambda _name: torch.zeros((1, 1)),
        )
        self.spec = SimpleNamespace(
            observations=SimpleNamespace(groups=()),
            action=SimpleNamespace(arm_dim=7),
        )
        self.action_manager = SimpleNamespace(total_action_dim=8)

    def delta_eef_channels(self, _actions: torch.Tensor) -> torch.Tensor:
        self.delta_calls += 1
        return torch.zeros((1, 8))

    def sensed_group(self, name: str) -> torch.Tensor:
        assert name == "camera"
        return torch.zeros((1, 2, 4, 4, 3), dtype=torch.uint8)


class _JointEnv:
    spec = SimpleNamespace(action=SimpleNamespace(arm_dim=7))

    @staticmethod
    def arm_channel_actions(targets: torch.Tensor) -> torch.Tensor:
        return targets * 2.0

    @staticmethod
    def gripper_channel_actions(widths: torch.Tensor) -> torch.Tensor:
        return widths * 25.0


@pytest.mark.parametrize("mode", ["relative_joint", "delta_joint"])
def test_joint_delta_modes_reject_invalid_responses(mode: str) -> None:
    policy, _ = _policy(
        mode,
        np.zeros((2, 7), dtype=np.float32),
        action_dim=8,
    )
    try:
        with pytest.raises(ValueError, match="must be"):
            policy.act(
                {"policy": torch.zeros((1, 8))},
                _camera(1),
            )
    finally:
        policy.close()


@pytest.mark.parametrize("mode", ["relative_joint", "delta_joint"])
def test_joint_delta_modes_reject_nan(mode: str) -> None:
    actions = np.full((2, 8), np.nan, dtype=np.float32)
    policy, _ = _policy(mode, actions)
    try:
        with pytest.raises(ValueError, match="NaN or Inf"):
            policy.act(
                {"policy": torch.zeros((1, 8))},
                _camera(1),
            )
    finally:
        policy.close()
