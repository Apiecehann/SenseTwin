"""Per-environment state shared by the native Bench environment."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from sensetwin.envs.sim2real_bench.randomization import EpisodeSpec


@dataclass(slots=True)
class EpisodeState:
    """Mutable state for one environment in a Bench batch."""

    spec: EpisodeSpec
    context: Any
    steps: int = 0
    active: bool = True
    first_success_step: int = -1
    total_return: float = 0.0
    event: dict[str, Any] | None = field(default=None)


class BenchTaskContext:
    """Task context whose unset scripted flags read as false-like zeros."""

    def __init__(self, **values: Any) -> None:
        self.__dict__.update(values)

    def __getattr__(self, name: str) -> float:
        if name.startswith("__") or self.__dict__.get("scripted", False):
            raise AttributeError(name)
        return 0.0
