"""Executes a prefix of an action chunk without owning model inference.

A policy predicts ``M`` actions. Runtime policy decides how many of them are
executed before the next prediction: ``N``. The executor keeps the full
prediction for diagnostics, advances an independent cursor per environment,
and makes a reset invalidate only the environments that were reset.
"""

from __future__ import annotations

from typing import Any

import torch

__all__ = ["ACTION_PREFIX", "ActionPrefixExecutor", "default_execute_steps"]

ACTION_PREFIX = "action_prefix"


def default_execute_steps(chunk_size: int) -> int:
    """Returns the default execution horizon for a prediction horizon."""
    if chunk_size < 1:
        raise ValueError(f"a chunk holds at least one action; got {chunk_size}")
    return (int(chunk_size) + 1) // 2


class ActionPrefixExecutor:
    """Replays the first ``N`` actions of an ``(B, M, A)`` chunk per row.

    Args:
        execute_steps: Actions to execute before replanning, or ``None`` for
            ``ceil(chunk_size / 2)``.
    """

    def __init__(self, execute_steps: int | None = None) -> None:
        if execute_steps is not None and int(execute_steps) < 1:
            raise ValueError(
                f"execute_steps must be positive; got {execute_steps}"
            )
        self._requested_steps = (
            None if execute_steps is None else int(execute_steps)
        )
        self._execute_steps: int | None = None
        self._chunk: torch.Tensor | None = None
        self._cursor: torch.Tensor | None = None

    @property
    def chunk_size(self) -> int | None:
        """Prediction horizon of the installed chunk, or ``None``."""
        if self._chunk is None:
            return None
        return int(self._chunk.shape[1])

    @property
    def batch_size(self) -> int | None:
        """Number of environments in the installed chunk, or ``None``."""
        if self._chunk is None:
            return None
        return int(self._chunk.shape[0])

    @property
    def execute_steps(self) -> int | None:
        """Effective execution horizon, or ``None`` before installation."""
        return self._execute_steps

    @property
    def uses_default_execute_steps(self) -> bool:
        """Whether the execution horizon came from ``ceil(M / 2)``."""
        return self._requested_steps is None

    def install(
        self,
        chunk: torch.Tensor,
        rows: torch.Tensor | None = None,
    ) -> None:
        """Installs a full chunk for all rows or a boolean subset.

        Args:
            chunk: ``(num_envs, M, action_dim)`` model-space actions.
            rows: Optional boolean mask selecting environments to refresh.
        """
        self._validate_chunk(chunk)
        self._prepare(chunk)
        assert self._chunk is not None and self._cursor is not None
        self._store(chunk, rows)

    def _store(
        self,
        chunk: torch.Tensor,
        rows: torch.Tensor | None,
    ) -> None:
        assert self._chunk is not None and self._cursor is not None
        if rows is None:
            self._chunk.copy_(chunk)
            self._cursor.zero_()
            return
        self._chunk[rows] = chunk[rows]
        self._cursor[rows] = 0

    def stale_rows(
        self,
        num_envs: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Returns a boolean mask of rows that need a new prediction."""
        if self._cursor is None:
            return torch.ones(num_envs, dtype=torch.bool, device=device)
        if int(self._cursor.shape[0]) != num_envs:
            raise ValueError(
                f"the executor holds {int(self._cursor.shape[0])} rows and "
                f"the environment has {num_envs}; clear it when the batch "
                "width changes"
            )
        assert self._execute_steps is not None
        return self._cursor >= self._execute_steps

    def action(self, num_envs: int) -> torch.Tensor:
        """Returns one action per environment and advances its cursor."""
        self._require_action(num_envs)
        assert self._chunk is not None and self._cursor is not None
        rows = torch.arange(num_envs, device=self._cursor.device)
        action = self._chunk[rows, self._cursor]
        self._cursor = self._cursor + 1
        return action

    def reset(self, env_ids: Any = None) -> None:
        """Marks all or selected rows stale without changing the plan."""
        if self._cursor is None or self._execute_steps is None:
            return
        self._mark_stale(env_ids)

    def _mark_stale(self, env_ids: Any) -> None:
        assert self._cursor is not None and self._execute_steps is not None
        if env_ids is None:
            self._cursor.fill_(self._execute_steps)
            return
        if not isinstance(env_ids, torch.Tensor):
            env_ids = torch.as_tensor(env_ids, dtype=torch.int64)
        self._cursor[env_ids.to(device=self._cursor.device)] = (
            self._execute_steps
        )

    def clear(self) -> None:
        """Drops the plan and its per-environment cursors."""
        self._execute_steps = None
        self._chunk = None
        self._cursor = None

    def plan(self, env_index: int = 0) -> torch.Tensor | None:
        """Returns one row's complete prediction, or ``None``."""
        if self._chunk is None:
            return None
        return self._chunk[int(env_index)]

    def plan_cursor(self, env_index: int = 0) -> int | None:
        """Returns the number of actions emitted from one row's plan."""
        if self._cursor is None:
            return None
        return int(self._cursor[int(env_index)])

    def _initialise(self, chunk: torch.Tensor, chunk_size: int) -> None:
        steps = (
            default_execute_steps(chunk_size)
            if self._requested_steps is None
            else self._requested_steps
        )
        if steps > chunk_size:
            raise ValueError(
                f"execute_steps {steps} is longer than the {chunk_size}-step "
                "model prediction"
            )
        self._execute_steps = int(steps)
        self._chunk = torch.zeros_like(chunk)
        self._cursor = torch.zeros(
            (int(chunk.shape[0]),),
            dtype=torch.int64,
            device=chunk.device,
        )

    def _prepare(self, chunk: torch.Tensor) -> None:
        if self._chunk is None:
            self._initialise(chunk, int(chunk.shape[1]))
            return
        if int(chunk.shape[1]) != self.chunk_size:
            raise ValueError(
                f"the model answered a chunk of {int(chunk.shape[1])} steps "
                f"after one of {self.chunk_size}; a chunk length is a "
                "property of the model, not of a call"
            )

    def _require_action(self, num_envs: int) -> None:
        self._require_installed()
        assert self._cursor is not None and self._execute_steps is not None
        self._require_batch(num_envs)
        self._require_prefix()

    def _require_installed(self) -> None:
        if self._chunk is None or self._cursor is None:
            raise RuntimeError("the executor has no action chunk to replay")

    def _require_batch(self, num_envs: int) -> None:
        assert self._cursor is not None
        if int(self._cursor.shape[0]) != num_envs:
            raise ValueError(
                f"the executor holds {int(self._cursor.shape[0])} rows and "
                f"the caller has {num_envs}"
            )

    def _require_prefix(self) -> None:
        assert self._cursor is not None and self._execute_steps is not None
        if bool((self._cursor >= self._execute_steps).any()):
            raise RuntimeError(
                "the executor was asked for an action after the execution "
                "prefix was spent; install a new chunk for stale rows first"
            )

    @staticmethod
    def _validate_chunk(chunk: torch.Tensor) -> None:
        if not isinstance(chunk, torch.Tensor) or chunk.ndim != 3:
            raise ValueError(
                "an action chunk must be a tensor shaped (num_envs, M, A)"
            )
        if min(int(size) for size in chunk.shape) < 1:
            raise ValueError(
                f"every action chunk axis must be positive; got "
                f"{tuple(chunk.shape)}"
            )
