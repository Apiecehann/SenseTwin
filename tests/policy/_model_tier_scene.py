"""The fake environment and model every model-tier case is pinned against.

An adapter reads an action manager, an observation manager and a model, so the same fakes are the scene under each
model-tier file: named groups of zeros that record which were asked for, and a model whose answer counts up so a case
can read which plan and which row it was handed off a single number.
"""

from __future__ import annotations

import torch


class _FakeActionManager:
    """The one attribute the adapter reads off the action manager."""

    total_action_dim = 4


class _FakeObservationManager:
    """Serves named groups of zeros and records which ones were asked for."""

    def __init__(self, dims: dict[str, int], num_envs: int) -> None:
        self.dims = dict(dims)
        self.num_envs = int(num_envs)
        self.group_obs_dim = {name: (dim,) for name, dim in self.dims.items()}
        self.computed: list[str] = []

    def compute_group(self, name: str) -> torch.Tensor:
        self.computed.append(name)
        return torch.full((self.num_envs, self.dims[name]), float(self.dims[name]))


class _FakeEnv:
    """The surface a model controller is allowed to touch."""

    def __init__(self, num_envs: int = 2, dims: dict[str, int] | None = None) -> None:
        self.num_envs = int(num_envs)
        self.device = torch.device("cpu")
        self.action_manager = _FakeActionManager()
        self.observation_manager = _FakeObservationManager(dims or {"policy": 5, "privileged": 3}, num_envs)


class _FakeModel:
    """Answers a fixed-length chunk whose value says which plan and which row it came from.

    Row ``r`` of plan ``p`` is ``10 * p + r`` on every action component, so a test can read both "how many times was the
    model asked" and "which row of which plan is this" off a single number.
    """

    def __init__(self, chunk: int = 1, action_dim: int = 4) -> None:
        self.chunk = int(chunk)
        self.action_dim = int(action_dim)
        self.seen: list[dict[str, torch.Tensor]] = []
        self.resets: list[object] = []
        self.calls = 0

    def act(self, observation: dict[str, torch.Tensor]) -> torch.Tensor:
        self.seen.append(dict(observation))
        self.calls += 1
        batch = int(next(iter(observation.values())).shape[0])
        rows = torch.arange(self.chunk, dtype=torch.float32).reshape(1, -1, 1)
        return torch.full((batch, self.chunk, self.action_dim), 10.0 * self.calls) + rows

    def reset(self, env_ids: object = None) -> None:
        self.resets.append(env_ids)
