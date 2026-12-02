"""Execution-facing state exposed by :class:`ModelController`.

The controller owns inference. This mixin exposes the executor's horizons and
the diagnostics that describe the installed plan without adding model logic.
"""

from __future__ import annotations

import torch

from sensetwin.learning.policies.chunk_execution import ACTION_PREFIX


class _ChunkExecutionMixin:
    @property
    def chunk_size(self) -> int | None:
        """Control steps the model predicts, or ``None`` before an answer."""
        return self.executor.chunk_size

    @property
    def prediction_steps(self) -> int | None:
        """Alias for :attr:`chunk_size`."""
        return self.executor.chunk_size

    @property
    def execution_steps(self) -> int | None:
        """Actions executed from each prediction before replanning."""
        return self.executor.execute_steps

    @property
    def execution_policy(self) -> str:
        """Name of the runtime policy that consumes action chunks."""
        return ACTION_PREFIX

    @property
    def uses_default_execute_steps(self) -> bool:
        """Whether the execution horizon came from ``ceil(M / 2)``."""
        return self.executor.uses_default_execute_steps

    def plan(self, env_index: int = 0) -> torch.Tensor | None:
        """Returns one environment's full prediction, ``(M, action_dim)``."""
        return self.executor.plan(env_index)

    def plan_cursor(self, env_index: int = 0) -> int | None:
        """Returns actions emitted from one row's current prediction."""
        return self.executor.plan_cursor(env_index)
