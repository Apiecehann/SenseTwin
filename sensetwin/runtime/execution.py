"""The control-step state machine shared by every production runner."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

__all__ = ["ExecutionResult", "WaveExecution", "WaveHooks"]


def _noop(*_args: Any) -> None:
    return None


def _continue() -> bool:
    return True


def _not_done() -> bool:
    return False


@dataclass(slots=True)
class WaveHooks:
    """Mode-specific operations called by :class:`WaveExecution`."""

    action: Callable[[], Any]
    open_step: Callable[[], bool] = _continue
    before_step: Callable[[int], Any] = _noop
    after_step: Callable[[Any, Any, Any, int], None] = _noop
    episode: Callable[[dict[str, Any], int], None] = _noop
    after_episodes: Callable[[int], None] = _noop
    done: Callable[[], bool] = _not_done
    close: Callable[[], None] = _noop


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    """How many steps one wave executed and how long it took."""

    steps: int
    wall_s: float


@dataclass(slots=True)
class WaveExecution:
    """Runs one live wave in the order every production mode shares."""

    env: Any
    max_steps: int
    hooks: WaveHooks
    steps: int = 0

    def run(self) -> ExecutionResult:
        """Executes steps until the mode is done or its budget expires."""
        started = time.perf_counter()
        try:
            self._run_loop()
        finally:
            self.hooks.close()
        return ExecutionResult(
            steps=self.steps,
            wall_s=time.perf_counter() - started,
        )

    def _run_loop(self) -> None:
        while (
            self.steps < int(self.max_steps)
            and not self.hooks.done()
        ):
            if not self.hooks.open_step():
                break
            action = self.hooks.action()
            capture = self.hooks.before_step(self.steps)
            step_result = self.env.step(action)
            self.hooks.after_step(
                action,
                capture,
                step_result,
                self.steps,
            )
            self.steps += 1
            self._finish_episodes(self.steps - 1)
            self.hooks.after_episodes(self.steps - 1)

    def _finish_episodes(self, step: int) -> None:
        for finished in self.env.drain_episodes():
            self.hooks.episode(finished, step)
