"""Episode records and their aggregate.

One :class:`EpisodeRecord` is written per finished episode. The field set is the minimum an eval report or a training
curve needs, and it is intentionally flat so ``metrics.jsonl`` can be read by anything that reads JSON lines::

    {"env_id": 3, "episode": 17, "steps": 240, "return": 12.5, "success": true,
     "first_success_step": 118, "terminated": true, "truncated": false}

``success`` is the **task's** verdict (the latched predicate), never the reward: reward shaping is a training device
and would otherwise flatter the numbers.
"""

from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

__all__ = ["EpisodeRecord", "MetricsRecorder", "MetricsSummary"]


@dataclass(slots=True)
class EpisodeRecord:
    """One finished episode.

    Attributes:
        env_id: Environment index the episode ran in.
        episode: Monotonic episode counter within that environment.
        steps: Number of environment steps the episode lasted.
        total_return: Sum of rewards over the episode.
        success: Whether the task's success predicate latched.
        first_success_step: Step at which success latched, or ``-1``.
        terminated: Whether the episode ended by a termination term rather than by the horizon.
        truncated: Whether the episode ended by time-out.
        extra: Anything else worth keeping per episode.
    """

    env_id: int
    episode: int
    steps: int
    total_return: float
    success: bool
    first_success_step: int = -1
    terminated: bool = False
    truncated: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def to_json_dict(self) -> dict[str, Any]:
        """Returns the record as a JSON-able dictionary.

        Returns:
            The record dictionary.
        """
        payload = asdict(self)
        extra = payload.pop("extra", {}) or {}
        payload.update(extra)
        return payload

    @property
    def steps_to_success(self) -> int | None:
        """Steps taken before the success predicate latched.

        Returns:
            The step count, or ``None`` if the episode never succeeded.
        """
        return self.first_success_step if self.first_success_step >= 0 else None


@dataclass(slots=True)
class MetricsSummary:
    """Aggregate over a run's episodes.

    Attributes:
        episodes: Number of finished episodes.
        successes: Number of episodes whose success predicate latched.
        success_rate: ``successes / episodes`` [-], or ``0.0`` with no episodes.
        mean_return: Mean total return per episode [-].
        mean_steps: Mean episode length in environment steps [-].
        mean_steps_to_success: Mean steps to success over the *successful* episodes only [-], or ``None``.
        min_steps: Shortest episode [-].
        max_steps: Longest episode [-].
    """

    episodes: int = 0
    successes: int = 0
    success_rate: float = 0.0
    mean_return: float = 0.0
    mean_steps: float = 0.0
    mean_steps_to_success: float | None = None
    min_steps: int = 0
    max_steps: int = 0

    def to_json_dict(self) -> dict[str, Any]:
        """Returns the summary as a JSON-able dictionary.

        Returns:
            The summary dictionary.
        """
        return asdict(self)

    def format_line(self) -> str:
        """Returns a one-line human summary.

        Returns:
            A single line, suitable for a log or a terminal.
        """
        rate = f"{100.0 * self.success_rate:.1f}%"
        steps_to_success = (
            f"{self.mean_steps_to_success:.1f}" if self.mean_steps_to_success is not None else "n/a"
        )
        return (
            f"episodes={self.episodes} success={self.successes} ({rate}) "
            f"return={self.mean_return:.3f} steps={self.mean_steps:.1f} "
            f"steps_to_success={steps_to_success} range=[{self.min_steps}, {self.max_steps}]"
        )


class MetricsRecorder:
    """Accumulates :class:`EpisodeRecord` objects and summarises them.

    The recorder is deliberately passive: the caller drains the environment's finished episodes into it, so the
    environment has no dependency on the logger and the recorder is testable without a simulator.
    """

    def __init__(self, expected_episodes: int | None = None) -> None:
        """Initialises the recorder.

        Args:
            expected_episodes: Optional target used to report progress; purely informational.
        """
        self.expected_episodes = expected_episodes
        self.records: list[EpisodeRecord] = []
        self._episode_counter: dict[int, int] = {}

    def next_episode_index(self, env_id: int) -> int:
        """Returns the episode counter for an environment and advances it.

        Args:
            env_id: Environment index.

        Returns:
            The episode number for the episode that just finished, starting at ``1``.
        """
        index = self._episode_counter.get(env_id, 0) + 1
        self._episode_counter[env_id] = index
        return index

    def add(self, record: EpisodeRecord) -> None:
        """Adds a record.

        Args:
            record: The finished episode.
        """
        self.records.append(record)

    def extend(self, records: Iterable[EpisodeRecord]) -> None:
        """Adds several records.

        Args:
            records: The finished episodes.
        """
        self.records.extend(records)

    def summary(self) -> MetricsSummary:
        """Aggregates the records.

        Returns:
            The summary.
        """
        if not self.records:
            return MetricsSummary()
        successes = [record for record in self.records if record.success]
        steps = [record.steps for record in self.records]
        steps_to_success = [record.steps_to_success for record in successes if record.steps_to_success is not None]
        return MetricsSummary(
            episodes=len(self.records),
            successes=len(successes),
            success_rate=len(successes) / len(self.records),
            mean_return=statistics.fmean(record.total_return for record in self.records),
            mean_steps=statistics.fmean(steps),
            mean_steps_to_success=statistics.fmean(steps_to_success) if steps_to_success else None,
            min_steps=min(steps),
            max_steps=max(steps),
        )
