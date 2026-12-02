"""Deterministic contracts for predict-M, execute-N chunk execution."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from sensetwin.learning.policies import ActionPrefixExecutor, ModelController


class _ObservationManager:
    group_obs_dim = {"policy": 2}

    def __init__(self, batch: int) -> None:
        self.batch = batch

    def compute_group(self, name: str) -> torch.Tensor:
        assert name == "policy"
        return torch.zeros((self.batch, 2), dtype=torch.float32)


class _Env:
    def __init__(self, batch: int = 2) -> None:
        self.num_envs = batch
        self.device = torch.device("cpu")
        self.observation_manager = _ObservationManager(batch)
        self.action_manager = SimpleNamespace(total_action_dim=2)
        self.spec = None


class _Model:
    cameras: tuple[str, ...] = ()
    sensor_groups: tuple[str, ...] = ()
    observation_names: tuple[str, ...] = ()
    space = ""
    representation = ""

    def __init__(self, chunk_size: int = 4) -> None:
        self.chunk_size = chunk_size
        self.calls = 0

    def act(self, observation: dict[str, torch.Tensor]) -> torch.Tensor:
        batch = int(observation["policy"].shape[0])
        env = torch.arange(batch)[:, None, None]
        step = torch.arange(self.chunk_size)[None, :, None]
        dim = torch.arange(2)[None, None, :]
        answer = self.calls * 100 + env * 10 + step + dim
        self.calls += 1
        return answer.to(dtype=torch.float32)

    def reset(self, env_ids=None) -> None:
        self.last_reset = env_ids


def _actions(model: _Model, count: int) -> torch.Tensor:
    controller = ModelController(model, groups=("policy",))
    env = _Env()
    return torch.stack([controller.act(env) for _ in range(count)])


def test_default_executes_ceil_half_of_prediction() -> None:
    model = _Model(chunk_size=5)
    controller = ModelController(model, groups=("policy",))
    env = _Env()

    for _ in range(4):
        controller.act(env)

    assert controller.prediction_steps == 5
    assert controller.execution_steps == 3
    assert controller.uses_default_execute_steps
    assert model.calls == 2


def test_default_predict_four_execute_two_replans_at_one_and_three() -> None:
    model = _Model(chunk_size=4)
    actions = _actions(model, count=5)

    assert model.calls == 3
    assert torch.equal(
        actions[:, 0, 0],
        torch.tensor([0.0, 1.0, 100.0, 101.0, 200.0]),
    )
    assert torch.equal(
        actions[:, 1, 0],
        torch.tensor([10.0, 11.0, 110.0, 111.0, 210.0]),
    )


def test_execute_one_replans_every_step() -> None:
    model = _Model(chunk_size=4)
    controller = ModelController(
        model,
        groups=("policy",),
        execute_steps=1,
    )
    env = _Env()

    for _ in range(4):
        controller.act(env)

    assert model.calls == 4
    assert controller.plan_cursor(0) == 1


def test_execute_full_chunk_is_complete_open_loop() -> None:
    model = _Model(chunk_size=4)
    controller = ModelController(
        model,
        groups=("policy",),
        execute_steps=4,
    )
    env = _Env()

    for _ in range(4):
        controller.act(env)

    assert model.calls == 1
    assert controller.plan_cursor(0) == 4


def test_partial_reset_replans_only_named_rows() -> None:
    model = _Model(chunk_size=4)
    controller = ModelController(
        model,
        groups=("policy",),
        execute_steps=2,
    )
    env = _Env()

    controller.act(env)
    controller.reset([0])
    actions = controller.act(env)

    assert model.calls == 2
    assert torch.equal(actions[:, 0], torch.tensor([100.0, 11.0]))
    assert torch.equal(controller.plan(0)[0], torch.tensor([100.0, 101.0]))
    assert torch.equal(controller.plan(1)[0], torch.tensor([10.0, 11.0]))


def test_plan_keeps_full_prediction_when_execution_prefix_is_shorter() -> None:
    model = _Model(chunk_size=4)
    controller = ModelController(
        model,
        groups=("policy",),
        execute_steps=2,
    )
    env = _Env()

    controller.act(env)
    controller.act(env)

    assert controller.plan_cursor(0) == 2
    assert controller.plan(0).shape == (4, 2)
    assert torch.equal(controller.plan(0)[:, 0], torch.tensor([0.0, 1.0,
                                                              2.0, 3.0]))


def test_executor_rejects_non_positive_execution_steps() -> None:
    with pytest.raises(ValueError, match="positive"):
        ActionPrefixExecutor(execute_steps=0)
    with pytest.raises(ValueError, match="positive"):
        ActionPrefixExecutor(execute_steps=-1)


def test_executor_rejects_execution_longer_than_prediction() -> None:
    executor = ActionPrefixExecutor(execute_steps=3)
    chunk = torch.zeros((1, 2, 2))
    with pytest.raises(ValueError, match="longer"):
        executor.install(chunk)


def test_executor_rejects_changing_prediction_horizon() -> None:
    executor = ActionPrefixExecutor()
    executor.install(torch.zeros((1, 4, 2)))
    with pytest.raises(ValueError, match="property of the model"):
        executor.install(torch.zeros((1, 5, 2)))


def test_executor_clear_forgets_installed_plan() -> None:
    executor = ActionPrefixExecutor()
    executor.install(torch.zeros((2, 4, 2)))
    executor.clear()

    assert executor.plan() is None
    assert executor.plan_cursor() is None
    assert executor.chunk_size is None
    assert executor.batch_size is None
